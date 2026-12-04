"""Strict, local input contracts. Models are not sandboxed."""

import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto


class ContractError(ValueError):
    """Invalid or unsupported input; not a failed optimization candidate."""


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ContractError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ContractError(f"non-finite JSON constant: {value}")

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ContractError("non-finite JSON number")
        return parsed

    return json.loads(
        Path(path).read_text(),
        object_pairs_hook=pairs,
        parse_constant=constant,
        parse_float=number,
    )


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def output_directory(path):
    """Commit a complete directory only; never overwrite previous experiments."""
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise ContractError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        yield staging
        # A concurrent writer must not be overwritten, even if its directory is empty.
        path.mkdir()
        try:
            for child in staging.iterdir():
                child.rename(path / child.name)
        except BaseException:
            shutil.rmtree(path)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def inspect_model(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 512 * 1024**2:
        raise ContractError("model missing or exceeds 512 MiB limit")
    try:
        model = onnx.load(path, load_external_data=False)
    except Exception as error:
        raise ContractError(f"cannot read ONNX model: {error}") from error
    if model.functions or model.graph.sparse_initializer:
        raise ContractError("local functions and sparse initializers are unsupported")

    def check_tensor(tensor):
        if tensor.data_location == TensorProto.EXTERNAL or tensor.external_data:
            raise ContractError("external tensor data is unsupported; use a self-contained ONNX")

    for tensor in model.graph.initializer:
        check_tensor(tensor)
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            raise ContractError(f"custom operator domain is unsupported: {node.domain}")
        if any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for a in node.attribute
        ):
            raise ContractError("control-flow/subgraphs are unsupported in v0.1")
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                check_tensor(attr.t)
            elif attr.type == onnx.AttributeProto.TENSORS:
                for tensor in attr.tensors:
                    check_tensor(tensor)
            elif attr.type in (
                onnx.AttributeProto.SPARSE_TENSOR,
                onnx.AttributeProto.SPARSE_TENSORS,
            ):
                raise ContractError("sparse tensor attributes are unsupported")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as error:
        raise ContractError(f"invalid ONNX graph: {error}") from error
    if not model.graph.input or not model.graph.output:
        raise ContractError("model must have inputs and outputs")
    types = {TensorProto.FLOAT: "float32", TensorProto.BOOL: "bool", TensorProto.INT64: "int64"}

    def specs(values):
        result = {}
        for value in values:
            typ = value.type.tensor_type
            shape = [d.dim_value for d in typ.shape.dim]
            if not shape or any(d <= 0 for d in shape) or np.prod(shape, dtype=object) > 2**20:
                raise ContractError(f"{value.name}: requires bounded, fixed, non-scalar shapes")
            if typ.elem_type not in types:
                raise ContractError(f"{value.name}: unsupported tensor dtype")
            if value.name in result:
                raise ContractError("duplicate graph binding")
            result[value.name] = {"dtype": types[typ.elem_type], "shape": shape}
        return result

    info = {
        "sha256": sha256(path),
        "size_bytes": path.stat().st_size,
        "inputs": specs(model.graph.input),
        "outputs": specs(model.graph.output),
        "opsets": {x.domain: x.version for x in model.opset_import},
        "operators": sorted({n.op_type for n in model.graph.node}),
    }
    if set(info["inputs"]) & {x.name for x in model.graph.initializer}:
        raise ContractError("overridable initializers are unsupported")
    return info


def session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    try:
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise ContractError(f"ONNX Runtime could not load model: {error}") from error


def run_session(sess, feeds):
    """Expose backend execution failures as actionable input/runtime errors."""
    try:
        return sess.run(None, feeds)
    except Exception as error:
        raise ContractError(f"ONNX Runtime inference failed: {error}") from error


class Dataset:
    """One NPZ row = one complete fixed-shape model invocation, including batch axis."""

    def __init__(self, manifest, specs):
        manifest = Path(manifest).resolve()
        obj = read_json(manifest)
        if not isinstance(obj, dict) or set(obj) != {"version", "arrays", "samples"}:
            raise ContractError("dataset requires exactly version, arrays, samples")
        if type(obj["version"]) is not int or obj["version"] != 1:
            raise ContractError("unsupported dataset version")
        rel = obj["arrays"]
        if (
            not isinstance(rel, str)
            or not rel
            or "\\" in rel
            or Path(rel).is_absolute()
            or any(x in ("", ".", "..") for x in rel.split("/"))
        ):
            raise ContractError("arrays must be a normalized relative path")
        archive = manifest.parent / rel
        if not archive.resolve().is_relative_to(manifest.parent):
            raise ContractError("arrays escape dataset directory")
        self.samples = obj["samples"]
        if not isinstance(self.samples, list) or not 1 <= len(self.samples) <= 10000:
            raise ContractError("dataset must have 1..10000 samples")
        for sample in self.samples:
            if (
                not isinstance(sample, dict)
                or set(sample) != {"id", "group", "condition"}
                or any(not isinstance(v, str) or not v or len(v) > 256 for v in sample.values())
            ):
                raise ContractError("samples need nonempty id, group, condition strings")
        if len({s["id"] for s in self.samples}) != len(self.samples):
            raise ContractError("duplicate sample IDs")
        # Validate NPY headers before numpy allocates from untrusted shapes. A small ZIP
        # can otherwise advertise enormous arrays in its embedded NPY headers.
        try:
            with zipfile.ZipFile(archive) as z:
                entries = z.infolist()
                if sum(i.file_size for i in entries) > 512 * 1024**2:
                    raise ContractError("uncompressed dataset exceeds 512 MiB")
                if len(z.namelist()) != len(set(z.namelist())):
                    raise ContractError("duplicate archive entries")
                if set(z.namelist()) != {f"{name}.npy" for name in specs}:
                    raise ContractError("archive entries do not match model inputs")
                for name, spec in specs.items():
                    with z.open(f"{name}.npy") as member:
                        version = np.lib.format.read_magic(member)
                        if version == (1, 0):
                            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                        elif version == (2, 0):
                            shape, _, dtype = np.lib.format.read_array_header_2_0(member)
                        else:
                            raise ContractError("dataset requires NPY format version 1 or 2")
                        expected = [len(self.samples), *spec["shape"]]
                        if list(shape) != expected or dtype != np.dtype(spec["dtype"]):
                            raise ContractError(f"{name}: dataset dtype or shape mismatch")
                        size = math.prod(shape) * dtype.itemsize
                        if z.getinfo(f"{name}.npy").file_size - member.tell() != size:
                            raise ContractError(f"{name}: array byte length does not match header")
        except (zipfile.BadZipFile, EOFError) as error:
            raise ContractError(f"invalid NPZ dataset: {error}") from error
        with np.load(archive, allow_pickle=False) as data:
            if set(data.files) != set(specs):
                raise ContractError("dataset bindings do not match model inputs")
            self.arrays = {}
            for name, spec in specs.items():
                a = data[name]
                if a.dtype != np.dtype(spec["dtype"]) or list(a.shape) != [
                    len(self.samples),
                    *spec["shape"],
                ]:
                    raise ContractError(f"{name}: dataset dtype or shape mismatch")
                if not np.isfinite(a).all():
                    raise ContractError(f"{name}: dataset contains non-finite data")
                self.arrays[name] = a
        self.provenance = {
            "manifest_sha256": sha256(manifest),
            "arrays_sha256": sha256(archive),
            "samples": len(self.samples),
            "groups": sorted(self.groups),
            "input_fingerprints": sorted(self.hashes()),
            "sample_ids": [sample["id"] for sample in self.samples],
        }

    @property
    def groups(self):
        return {s["group"] for s in self.samples}

    def feed(self, index):
        return {k: np.ascontiguousarray(v[index]) for k, v in self.arrays.items()}

    def hashes(self):
        return {
            hashlib.sha256(
                b"".join(k.encode() + self.arrays[k][i].tobytes() for k in sorted(self.arrays))
            ).hexdigest()
            for i in range(len(self.samples))
        }


def disjoint(calibration, validation):
    if calibration.groups & validation.groups:
        raise ContractError("calibration and validation groups overlap")
    if {s["id"] for s in calibration.samples} & {s["id"] for s in validation.samples}:
        raise ContractError("calibration and validation IDs overlap")
    if calibration.hashes() & validation.hashes():
        raise ContractError("identical model inputs occur across calibration and validation")
