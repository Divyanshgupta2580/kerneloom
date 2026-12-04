import json
import subprocess
from pathlib import Path

import pytest

from kerneloom.bridge import export_ambit
from kerneloom.cli import main
from kerneloom.contracts import ContractError, read_json
from kerneloom.demo import create_demo


@pytest.fixture
def fixture(tmp_path):
    data = create_demo(tmp_path / "data")
    executable = tmp_path / "ambit"
    executable.write_text("mock")
    return data, executable, tmp_path / "package"


def test_native_verification_happens_before_package_commit(fixture, monkeypatch):
    data, executable, destination = fixture
    calls = []

    def verify(args, **kwargs):
        calls.append(args)
        assert args[:2] == [str(executable.resolve()), "validate"]
        stage = Path(args[2])
        assert stage != destination
        assert not destination.exists()
        assert read_json(stage / "manifest.json")["validation"] == {
            "cases": ["normal", *[f"case_{i}" for i in range(1, 24)]],
            "atol": 1e-5,
            "rtol": 1e-4,
        }
        assert kwargs == {"capture_output": True, "text": True, "timeout": 30, "check": True}
        return subprocess.CompletedProcess(args, 0, '{"passed":24}', "")

    monkeypatch.setattr(subprocess, "run", verify)
    assert (
        export_ambit(data / "model.onnx", data / "test.json", destination, verify_with=executable)
        == destination
    )
    assert len(calls) == 1
    assert (destination / "manifest.json").is_file()


@pytest.mark.parametrize("failure", ["mismatch", "timeout", "exec"])
def test_failed_verification_cleans_export(fixture, monkeypatch, failure):
    data, executable, destination = fixture

    def verify(args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 30)
        if failure == "exec":
            raise PermissionError("not executable")
        raise subprocess.CalledProcessError(1, args, stderr="E_VALIDATION: numerical mismatch")

    monkeypatch.setattr(subprocess, "run", verify)
    with pytest.raises(ContractError, match="Ambit"):
        export_ambit(data / "model.onnx", data / "test.json", destination, verify_with=executable)
    assert not destination.exists()
    assert not list(destination.parent.glob(".package-*"))


def test_missing_validator_does_not_commit(fixture):
    data, _, destination = fixture
    with pytest.raises(ContractError, match="local Ambit executable"):
        export_ambit(
            data / "model.onnx",
            data / "test.json",
            destination,
            verify_with=destination.parent / "missing",
        )
    assert not destination.exists()


def test_cli_reports_actual_verification_state(fixture, monkeypatch, capsys):
    data, executable, destination = fixture
    monkeypatch.setattr(
        subprocess, "run", lambda args, **kwargs: subprocess.CompletedProcess(args, 0)
    )
    assert (
        main(
            [
                "export-ambit",
                "--model",
                str(data / "model.onnx"),
                "--cases",
                str(data / "test.json"),
                "--out",
                str(destination),
                "--verify-with",
                str(executable),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["native_validation"] == "passed"
    assert (
        main(
            [
                "export-ambit",
                "--model",
                str(data / "model.onnx"),
                "--cases",
                str(data / "test.json"),
                "--out",
                str(destination.parent / "unverified"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["native_validation"] == "not_run"
