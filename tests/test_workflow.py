import numpy as np
import onnx
import pytest

from kerneloom.bridge import export_ambit
from kerneloom.calibration import select
from kerneloom.cli import main
from kerneloom.contracts import (
    ContractError,
    Dataset,
    disjoint,
    inspect_model,
    output_directory,
    read_json,
    write_json,
)
from kerneloom.demo import create_demo
from kerneloom.engine import Settings, choose, optimize, report_html
from kerneloom.metrics import fidelity


@pytest.fixture
def demo(tmp_path):
    create_demo(tmp_path / "demo")
    return tmp_path / "demo"


def load(demo, split="calibration"):
    return Dataset(demo / f"{split}.json", inspect_model(demo / "model.onnx")["inputs"])


@pytest.mark.parametrize("architecture", ["mlp", "conv"])
def test_actual_ptq_and_package(tmp_path, architecture):
    demo = create_demo(tmp_path / architecture, architecture)
    run = tmp_path / "run"
    result = optimize(
        demo / "model.onnx",
        demo / "calibration.json",
        demo / "validation.json",
        run,
        Settings(repeats=3, warmup=1, calibration_count=8),
    )
    assert any(c["status"] == "ok" for c in result["candidates"])
    assert (run / "report.html").exists()
    assert result["baseline"]["fidelity"]["max_relative_l2"] == 0
    candidate = next(c for c in result["candidates"] if c["status"] == "ok")
    assert candidate["fidelity"]["exact_outputs_match"]
    assert set(candidate["fidelity"]["by_condition"]) == {
        "normal",
        "missing",
        "noisy",
        "low_amplitude",
    }
    assert candidate["timing"]["p50_ms"] > 0
    graph = run / f"{candidate['name']}.onnx"
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(demo / "model.onnx"),
                "--model",
                str(graph),
                "--data",
                str(demo / "test.json"),
                "--run",
                str(run),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(demo / "model.onnx"),
                "--model",
                str(graph),
                "--data",
                str(demo / "validation.json"),
                "--run",
                str(run),
            ]
        )
        == 2
    )
    package = export_ambit(graph, demo / "test.json", tmp_path / "package")
    manifest = read_json(package / "manifest.json")
    from kerneloom.contracts import sha256

    for artifact in manifest["artifacts"]:
        assert artifact["sha256"] == sha256(package / artifact["path"])
    assert manifest["validation"]["cases"][0] == "normal"
    assert "valid" in read_json(package / "normal.expected.json")


def test_sampler_reproducibility_and_budget(demo):
    data = load(demo)
    a = select(data, 12, seed=9)
    assert a == select(data, 12, seed=9)
    assert len(set(a)) == 12
    assert len(select(data, 100)) == 48
    assert any(not data.arrays["present"][i].any() for i in a)
    assert any(data.arrays["present"][i].any() for i in a)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_bad_sampler_count(demo, bad):
    with pytest.raises(ContractError):
        select(load(demo), bad)


def test_groups_rejected(demo):
    with pytest.raises(ContractError, match="groups"):
        disjoint(load(demo), load(demo))


def test_duplicate_inputs_rejected_even_with_new_ids(demo):
    data = load(demo)
    other = load(demo)
    other.samples = [dict(s, group="new-" + s["group"], id="new-" + s["id"]) for s in other.samples]
    with pytest.raises(ContractError, match="identical"):
        disjoint(data, other)


@pytest.mark.parametrize("mutation", ["dtype", "nan", "binding", "shape"])
def test_invalid_array(demo, mutation):
    file = demo / "calibration.npz"
    with np.load(file) as data:
        arrays = {k: data[k] for k in data.files}
    if mutation == "dtype":
        arrays["signal"] = arrays["signal"].astype("f8")
    elif mutation == "nan":
        arrays["signal"][0, 0, 0, 0] = np.nan
    elif mutation == "binding":
        arrays["extra"] = np.zeros(1)
    else:
        arrays["signal"] = arrays["signal"][:, :, :10]
    np.savez(file, **arrays)
    with pytest.raises(ContractError):
        load(demo)


@pytest.mark.parametrize("path", ["../outside.npz", "/tmp/data.npz", "a//b.npz", "./data.npz"])
def test_dataset_path_rejected(demo, path):
    p = demo / "calibration.json"
    obj = read_json(p)
    obj["arrays"] = path
    write_json(p, obj)
    with pytest.raises(ContractError):
        load(demo)


def test_duplicate_json_keys(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"a":1,"a":2}')
    with pytest.raises(ContractError):
        read_json(p)


def test_duplicate_sample_ids(demo):
    p = demo / "calibration.json"
    obj = read_json(p)
    obj["samples"][1]["id"] = obj["samples"][0]["id"]
    write_json(p, obj)
    with pytest.raises(ContractError, match="IDs"):
        load(demo)


def test_dynamic_shape_rejected(demo):
    p = demo / "model.onnx"
    graph = onnx.load(p)
    graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    onnx.save(graph, p)
    with pytest.raises(ContractError, match="fixed"):
        inspect_model(p)


def test_external_weights_rejected(demo):
    p = demo / "model.onnx"
    graph = onnx.load(p)
    onnx.save_model(
        graph,
        p,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=0,
    )
    with pytest.raises(ContractError, match="external"):
        inspect_model(p)


def test_output_safety_and_cleanup(tmp_path):
    dest = tmp_path / "run"
    with pytest.raises(RuntimeError), output_directory(dest) as stage:
        (stage / "partial").write_text("x")
        raise RuntimeError("failed")
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []
    dest.mkdir()
    with pytest.raises(ContractError), output_directory(dest):
        pass
    assert dest.exists()


def test_fidelity_catches_invalidity_and_zero_collapse():
    r = [{"values": np.array([[1.0, 2.0]], "f4"), "valid": np.array([True])}]
    c = [{"values": np.zeros((1, 2), "f4"), "valid": np.array([False])}]
    m = fidelity(r, c, [{"condition": "missing"}])
    assert m["max_relative_l2"] == 1
    assert m["min_cosine"] == 0
    assert not m["exact_outputs_match"]


def test_fidelity_nonfinite():
    with pytest.raises(ContractError):
        fidelity([{"x": np.array([np.nan])}], [{"x": np.array([1.0])}], [{"condition": "normal"}])


@pytest.mark.parametrize(
    "settings",
    [
        {"repeats": 0},
        {"seed": -1},
        {"threads": True},
        {"min_cosine": float("nan")},
        {"max_candidates": 100},
        {"objective": "magic"},
        {"max_relative_l2": -1},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ContractError):
        Settings(**settings).validate()


def test_no_feasible_and_objective_selection():
    quality = {"exact_outputs_match": True, "max_relative_l2": 0.01, "min_cosine": 0.999}
    base = {"size_bytes": 100, "timing": {"p50_ms": 1}}
    candidate = {
        "name": "x",
        "status": "ok",
        "size_bytes": 50,
        "timing": {"p50_ms": 2},
        "fidelity": quality,
    }
    assert choose([candidate], base, Settings()) == "x"
    assert choose([candidate], base, Settings(objective="latency")) is None
    candidate["fidelity"]["exact_outputs_match"] = False
    assert choose([candidate], base, Settings()) is None


def test_report_escapes_untrusted_text():
    s = report_html(
        {"selected": None, "baseline": {"name": "<script>", "status": "ok"}, "candidates": []}
    )
    assert "<script>" not in s
    assert "&lt;script&gt;" in s


def test_cli_bad_settings_no_run(demo, tmp_path, capsys):
    p = tmp_path / "settings.json"
    p.write_text('{"unknown": true}')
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
                "--settings",
                str(p),
                "--out",
                str(tmp_path / "run"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "run").exists()
    assert "kerneloom:" in capsys.readouterr().err


def test_all_backend_failures_preserve_report(demo, tmp_path, monkeypatch):
    from kerneloom import engine

    def fail(*args, **kwargs):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(engine, "quantize_dynamic", fail)
    monkeypatch.setattr(engine, "quantize_static", fail)
    run = tmp_path / "failed-run"
    report = optimize(
        demo / "model.onnx",
        demo / "calibration.json",
        demo / "validation.json",
        run,
        Settings(repeats=2, warmup=1),
    )
    assert report["status"] == "no_feasible_candidate"
    assert all(c["status"] == "failed" for c in report["candidates"])
    assert all("backend unavailable" in c["error"] for c in report["candidates"])
    assert not (run / "selected.onnx").exists()
    assert (run / "reference.onnx").exists()
    assert read_json(run / "report.json")["selected"] is None


def test_relabeling_development_data_cannot_bypass_holdout(demo, tmp_path):
    run = tmp_path / "run"
    report = optimize(
        demo / "model.onnx",
        demo / "calibration.json",
        demo / "validation.json",
        run,
        Settings(repeats=2, warmup=1, max_candidates=1),
    )
    candidate = next(c for c in report["candidates"] if c["status"] == "ok")
    reused = read_json(demo / "validation.json")
    for i, sample in enumerate(reused["samples"]):
        sample.update(id=f"fresh-{i}", group="fresh-group")
    write_json(demo / "relabelled.json", reused)
    assert (
        main(
            [
                "evaluate",
                "--reference",
                str(demo / "model.onnx"),
                "--model",
                str(run / f"{candidate['name']}.onnx"),
                "--data",
                str(demo / "relabelled.json"),
                "--run",
                str(run),
            ]
        )
        == 2
    )
