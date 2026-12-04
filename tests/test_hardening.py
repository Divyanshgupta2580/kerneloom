import json
import zipfile
from io import BytesIO

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from kerneloom.cli import main
from kerneloom.contracts import ContractError, Dataset, inspect_model, read_json, write_json
from kerneloom.demo import create_demo
from kerneloom.evaluation import validate_run_report
from kerneloom.metrics import fidelity


def test_batched_fidelity_does_not_hide_small_row_collapse():
    reference = [{"values": np.array([[1000.0, 1000.0], [0.01, 0.01]], dtype="f4")}]
    candidate = [{"values": np.array([[1000.0, 1000.0], [0.0, 0.0]], dtype="f4")}]
    result = fidelity(reference, candidate, [{"condition": "normal"}])
    assert result["max_relative_l2"] == 1.0
    assert result["min_cosine"] == 0.0


def test_overflowing_json_number(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('{"threshold": 1e999}')
    with pytest.raises(ContractError, match="non-finite"):
        read_json(path)


def test_external_constant_rejected_before_checker(tmp_path):
    tensor = TensorProto(name="payload", data_type=TensorProto.FLOAT, dims=[1])
    tensor.data_location = TensorProto.EXTERNAL
    tensor.external_data.add(key="location", value="outside.bin")
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Constant", [], ["y"], value=tensor)],
            "external",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    path = tmp_path / "external.onnx"
    path.write_bytes(model.SerializeToString())
    with pytest.raises(ContractError, match="external tensor"):
        inspect_model(path)


@pytest.mark.parametrize("content", [b"not a protobuf", b""])
def test_corrupt_model_cli_error(tmp_path, capsys, content):
    path = tmp_path / "corrupt.onnx"
    path.write_bytes(content)
    assert main(["inspect", str(path)]) == 2
    assert "kerneloom:" in capsys.readouterr().err


def test_npz_header_rejected_before_numpy_allocation(tmp_path, monkeypatch):
    manifest = tmp_path / "data.json"
    write_json(
        manifest,
        {
            "version": 1,
            "arrays": "data.npz",
            "samples": [{"id": "1", "group": "a", "condition": "normal"}],
        },
    )
    payload = BytesIO()
    np.lib.format.write_array_header_1_0(
        payload, {"descr": "<f4", "fortran_order": False, "shape": (1000000000000, 1)}
    )
    with zipfile.ZipFile(tmp_path / "data.npz", "w") as archive:
        archive.writestr("x.npy", payload.getvalue())

    def forbidden(*args, **kwargs):
        pytest.fail("numpy load called before shape validation")

    monkeypatch.setattr(np, "load", forbidden)
    with pytest.raises(ContractError, match="shape mismatch"):
        Dataset(manifest, {"x": {"dtype": "float32", "shape": [1]}})


def test_truncated_npz_cli_error(tmp_path, capsys):
    demo = create_demo(tmp_path / "demo")
    (demo / "calibration.npz").write_bytes(b"not a zip")
    assert (
        main(
            [
                "optimize",
                "--model",
                str(demo / "model.onnx"),
                "--calibration",
                str(demo / "calibration.json"),
                "--validation",
                str(demo / "validation.json"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )
    assert "invalid NPZ" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("report", [None, [], {}, {"format_version": True}])
def test_malformed_report_is_contract_error(report):
    with pytest.raises(ContractError, match="invalid optimization report"):
        validate_run_report(report)


def test_doctor_executes_native_cpu(capsys):
    assert main(["doctor"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["self_test"] == "passed"
    assert result["provider"] == "CPUExecutionProvider"


@pytest.mark.parametrize("architecture", ["mlp", "conv"])
def test_one_command_first_run(tmp_path, capsys, architecture):
    destination = tmp_path / "first-run"
    assert main(["demo", "--run", "--architecture", architecture, "--out", str(destination)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["synthetic"]
    assert result["status"] == "selected"
    report = read_json(destination / "run" / "report.json")
    evaluated = read_json(destination / "evaluation.json")
    assert evaluated["data"]["samples"] == 24
    assert evaluated["fidelity"]["exact_outputs_match"]
    assert evaluated["candidate_sha256"] in [c.get("sha256") for c in report["candidates"]]
    assert main(["demo", "--run", "--out", str(destination)]) == 2


def test_native_inference_error_is_actionable(tmp_path, capsys):
    # ONNX-valid graph, but runtime-invalid indices. Inspection alone cannot catch this.
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Gather", ["x", "index"], ["y"], axis=0)],
            "bad-gather",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            [helper.make_tensor("index", TensorProto.INT64, [1], [99])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    for split, value in (("calibration", 1.0), ("validation", 2.0)):
        np.savez(tmp_path / f"{split}.npz", x=np.array([[value, value]], dtype="f4"))
        write_json(
            tmp_path / f"{split}.json",
            {
                "version": 1,
                "arrays": f"{split}.npz",
                "samples": [{"id": split, "group": split, "condition": "normal"}],
            },
        )
    assert (
        main(
            [
                "optimize",
                "--model",
                str(path),
                "--calibration",
                str(tmp_path / "calibration.json"),
                "--validation",
                str(tmp_path / "validation.json"),
                "--out",
                str(tmp_path / "run"),
            ]
        )
        == 2
    )
    assert "ONNX Runtime inference failed" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
