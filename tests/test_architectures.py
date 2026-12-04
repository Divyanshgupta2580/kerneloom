import onnx
import pytest
from onnx import TensorProto, helper

from kerneloom.compatibility import model_compatibility
from kerneloom.contracts import ContractError
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate


@pytest.mark.parametrize(
    "architecture,operators",
    [
        ("tcn", {"Conv", "Add", "GlobalAveragePool"}),
        ("lstm", {"LSTM", "MatMul"}),
        ("attention", {"Softmax", "LayerNormalization", "MatMul", "Add"}),
    ],
)
def test_architecture_contract_execution_quantization(tmp_path, architecture, operators):
    fixture = create_demo(tmp_path / "fixture", architecture)
    graph = fixture / "model.onnx"
    compatibility = model_compatibility(graph, fixture / "validation.json")
    assert compatibility["runtime_load"] == "passed"
    assert compatibility["execution"]["samples"] == 24
    assert operators <= compatibility["operator_counts"].keys()
    assert compatibility["recipes"]["dynamic_int8"]["target_nodes"]
    assert compatibility["recipes"]["static_qdq_int8"]["target_nodes"]

    run = tmp_path / "run"
    report = optimize(
        graph,
        fixture / "calibration.json",
        fixture / "validation.json",
        run,
        Settings(repeats=3, warmup=1, calibration_count=32),
    )
    dynamic = next(c for c in report["candidates"] if c["name"] == "dynamic_int8")
    assert dynamic["status"] == "ok"
    assert dynamic["quality_pass"]
    assert dynamic["fidelity"]["exact_outputs_match"]
    # Static candidates must be recorded even if they fail the configured quality gate.
    static = next(c for c in report["candidates"] if c["name"] == "static_stratified")
    assert static["status"] == "ok"
    assert "quality_pass" in static
    heldout = evaluate(graph, run / "dynamic_int8.onnx", fixture / "test.json", run)
    assert heldout["fidelity"]["exact_outputs_match"]
    assert heldout["data"]["samples"] == 24
    if architecture == "lstm":
        transformed = onnx.load(run / "dynamic_int8.onnx")
        assert sum(n.op_type == "LSTM" for n in transformed.graph.node) == 1
        assert compatibility["recipes"]["dynamic_int8"]["untargeted_operator_counts"]["LSTM"] == 1
        excluded = next(c for c in report["candidates"] if c["name"] == "static_exclude_0")
        assert excluded["status"] == "failed"
        assert "no quantizable operators" in excluded["error"]


def test_compatibility_does_not_invent_execution_evidence(tmp_path):
    fixture = create_demo(tmp_path / "fixture", "tcn")
    result = model_compatibility(fixture / "model.onnx")
    assert result["execution"]["status"] == "not_run"
    assert result["runtime_load"] == "passed"


def test_non_target_graph_is_not_claimed_quantizable(tmp_path):
    path = tmp_path / "identity.onnx"
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "identity",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.save(model, path)
    result = model_compatibility(path)
    assert all(not r["target_nodes"] for r in result["recipes"].values())


def test_custom_domain_is_rejected_not_claimed_supported(tmp_path):
    path = tmp_path / "custom.onnx"
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Encoder", ["x"], ["y"], domain="custom.sensor")],
            "custom",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        ),
        opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("custom.sensor", 1)],
        ir_version=10,
    )
    onnx.save(model, path)
    with pytest.raises(ContractError, match="custom operator domain"):
        model_compatibility(path)
