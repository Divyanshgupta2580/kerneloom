"""Independent representation evaluation with optional optimization provenance checks."""

from pathlib import Path

from .contracts import ContractError, Dataset, inspect_model, read_json, session
from .metrics import fidelity, outputs
from .tasks import classification


def evaluate(
    reference, model, manifest, run_directory=None, *, labels=None, classification_output=None
):
    if (labels is None) != (classification_output is None):
        raise ContractError("provide both labels and classification_output for task evaluation")
    info = inspect_model(reference)
    target = inspect_model(model)
    if target["inputs"] != info["inputs"] or target["outputs"] != info["outputs"]:
        raise ContractError("candidate and reference contracts differ")
    data = Dataset(manifest, info["inputs"])
    if run_directory:
        run = read_json(Path(run_directory) / "report.json")
        validate_run_report(run)
        if info["sha256"] != run["model"]["sha256"]:
            raise ContractError("reference does not match optimization run")
        known = [c["sha256"] for c in run["candidates"] if c["status"] == "ok"]
        if target["sha256"] not in known:
            raise ContractError("candidate is not from optimization run")
        if data.groups & (set(run["calibration"]["groups"]) | set(run["validation"]["groups"])):
            raise ContractError("held-out groups overlap optimization data")
        prior_hashes = set(run["calibration"]["input_fingerprints"]) | set(
            run["validation"]["input_fingerprints"]
        )
        prior_ids = set(run["calibration"]["sample_ids"]) | set(run["validation"]["sample_ids"])
        if data.hashes() & prior_hashes or {s["id"] for s in data.samples} & prior_ids:
            raise ContractError("held-out inputs or IDs overlap optimization data")
    reference_outputs = outputs(session(reference), data)
    candidate_outputs = outputs(session(model), data)
    result = {
        "data": data.provenance,
        "reference_sha256": info["sha256"],
        "candidate_sha256": target["sha256"],
        "fidelity": fidelity(
            reference_outputs,
            candidate_outputs,
            data.samples,
        ),
        "scope": "representation fidelity; no task accuracy claim",
    }
    if labels is not None:
        result["task"] = classification(
            reference_outputs, candidate_outputs, data.samples, labels, classification_output
        )
        result["scope"] = "representation fidelity and explicit labeled classification evaluation"
    return result


def validate_run_report(run):
    """Validate the provenance fields needed for holdout checks, without trusting shape."""

    def strings(value):
        return (
            isinstance(value, list) and bool(value) and all(isinstance(v, str) and v for v in value)
        )

    try:
        if (
            not isinstance(run, dict)
            or type(run["format_version"]) is not int
            or run["format_version"] != 1
        ):
            raise ValueError("unsupported report format")
        if not isinstance(run["model"]["sha256"], str) or len(run["model"]["sha256"]) != 64:
            raise ValueError("missing reference hash")
        if not isinstance(run["candidates"], list):
            raise TypeError("invalid candidates")
        for candidate in run["candidates"]:
            if candidate["status"] not in ("ok", "failed"):
                raise ValueError("invalid candidate status")
            if candidate["status"] == "ok" and (
                not isinstance(candidate["sha256"], str) or len(candidate["sha256"]) != 64
            ):
                raise ValueError("missing candidate hash")
        for split in ("calibration", "validation"):
            for field in ("groups", "input_fingerprints", "sample_ids"):
                if not strings(run[split][field]):
                    raise ValueError(f"invalid {split} {field}")
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError(f"invalid optimization report: {error}") from error
