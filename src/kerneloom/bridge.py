"""Conservative Ambit 0.2 package writer for already optimized stock-ONNX graphs."""

import shutil
import subprocess
from pathlib import Path

from .contracts import (
    ContractError,
    Dataset,
    inspect_model,
    output_directory,
    session,
    sha256,
    write_json,
)
from .metrics import outputs


def export_ambit(model, data, destination, name="kerneloom-encoder", *, verify_with=None):
    import re

    if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name):
        raise ContractError("invalid package name")
    info = inspect_model(model)
    if info["opsets"].get("", info["opsets"].get("ai.onnx")) != 18:
        raise ContractError("Ambit bridge requires standard ONNX opset 18")
    out = info["outputs"]
    if (
        set(out) != {"values", "valid"}
        or out["values"]["dtype"] != "float32"
        or out["valid"]["dtype"] != "bool"
        or out["valid"]["shape"] != [out["values"]["shape"][0]]
    ):
        raise ContractError("bridge requires values float32 [B,...] and valid bool [B]")
    if any(s["dtype"] not in ("float32", "bool") for s in info["inputs"].values()):
        raise ContractError("bridge supports float32/bool inputs only")
    dataset = Dataset(data, info["inputs"])
    if len(dataset.samples) > 64:
        raise ContractError("provide at most 64 non-sensitive conformance cases")
    expected = outputs(session(model), dataset)

    def tensor(a):
        return {"dtype": str(a.dtype), "shape": list(a.shape), "data": a.ravel().tolist()}

    with output_directory(destination) as root:
        shutil.copyfile(model, root / "pipeline.onnx")
        cases = []
        for i, row in enumerate(expected):
            case = "normal" if i == 0 else f"case_{i}"
            cases.append(case)
            write_json(
                root / f"{case}.request.json",
                {"inputs": {k: tensor(v) for k, v in dataset.feed(i).items()}},
            )
            write_json(root / f"{case}.expected.json", {k: tensor(v) for k, v in row.items()})
        (root / "MODEL_CARD.md").write_text(
            "# Kerneloom export\n\nAlready optimized graph; conformance targets come from this "
            "graph, not the original FP32 model. No task accuracy claim.\n\n"
            "Input contract: caller-provided prealigned tensors; graph behavior is preserved. "
            "Any raw-stream resampling/units frontend remains the caller’s responsibility.\n\n"
            f"Source SHA-256: {info['sha256']}\n\n"
            "License and training provenance: inherit from the source model; verify before redistribution.\n"
        )
        artifacts = [
            {"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(root.iterdir())
        ]
        manifest = {
            "package_format_version": "0.2",
            "name": name,
            "package_version": "0.1.0",
            "profile": "feature_only",
            "graph": "pipeline.onnx",
            "opset": 18,
            "artifacts": artifacts,
            "inputs": info["inputs"],
            "outputs": info["outputs"],
            "modality_registry": {
                "note": "Preserved model bindings; caller supplies prealigned tensors."
            },
            "preprocessing": {"mode": "in_graph"},
            "runtime_compatibility": {
                "api": "0.2",
                "backend": "onnxruntime",
                "minimum_version": "1.23.2",
            },
            "resources": {"max_tensor_elements": 1048576, "max_request_bytes": 16777216},
            "temporal_policy": {"mode": "prealigned_window"},
            "task": {"type": "embedding"},
            "validation": {"cases": cases, "atol": 1e-5, "rtol": 1e-4},
        }
        write_json(root / "manifest.json", manifest)
        if verify_with is not None:
            executable = Path(verify_with).expanduser().resolve()
            if not executable.is_file():
                raise ContractError("--verify-with must name a local Ambit executable file")
            try:
                subprocess.run(
                    [str(executable), "validate", str(root)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
            except subprocess.TimeoutExpired as error:
                raise ContractError("Ambit native validation timed out after 30 seconds") from error
            except subprocess.CalledProcessError as error:
                detail = (error.stderr or error.stdout or "no validator diagnostic").strip()
                raise ContractError(f"Ambit native validation failed: {detail[:2000]}") from error
            except OSError as error:
                raise ContractError(f"could not execute Ambit validator: {error}") from error
    return Path(destination)
