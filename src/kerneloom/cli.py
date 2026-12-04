"""Small CLI, explicit files, no hidden downloads or training."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bridge import export_ambit
from .contracts import ContractError, Dataset, inspect_model, read_json, session
from .demo import create_demo
from .engine import Settings, optimize
from .metrics import fidelity, outputs


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kerneloom")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="create random synthetic fixtures; no trained model")
    demo.add_argument("--out", required=True)
    demo.add_argument("--architecture", choices=["mlp", "conv"], default="mlp")
    inspect = sub.add_parser("inspect", help="check supported ONNX graph contract")
    inspect.add_argument("model")
    opt = sub.add_parser("optimize", help="bounded PTQ search using development data")
    opt.add_argument("--model", required=True)
    opt.add_argument("--calibration", required=True)
    opt.add_argument("--validation", required=True)
    opt.add_argument("--out", required=True)
    opt.add_argument("--settings", help="strict JSON object; keys documented in Settings")
    evaluate = sub.add_parser("evaluate", help="compare a candidate with its reference on new data")
    evaluate.add_argument("--reference", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--run", help="prior optimization run; reject reused development groups")
    bridge = sub.add_parser(
        "export-ambit", help="export supported graph; verify with native ambit validate"
    )
    bridge.add_argument("--model", required=True)
    bridge.add_argument("--cases", required=True)
    bridge.add_argument("--out", required=True)
    bridge.add_argument("--name", default="kerneloom-encoder")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = {"created": str(create_demo(args.out, args.architecture)), "synthetic": True}
        elif args.command == "inspect":
            result = inspect_model(args.model)
        elif args.command == "optimize":
            obj = read_json(args.settings) if args.settings else {}
            if not isinstance(obj, dict):
                raise ContractError("settings must be an object")
            result = optimize(
                args.model, args.calibration, args.validation, args.out, Settings(**obj)
            )
            result = {
                "status": result["status"],
                "selected": result["selected"],
                "report": str(Path(args.out) / "report.html"),
            }
        elif args.command == "evaluate":
            info = inspect_model(args.reference)
            target = inspect_model(args.model)
            if target["inputs"] != info["inputs"] or target["outputs"] != info["outputs"]:
                raise ContractError("candidate and reference contracts differ")
            data = Dataset(args.data, info["inputs"])
            if args.run:
                run = read_json(Path(args.run) / "report.json")
                if info["sha256"] != run["model"]["sha256"]:
                    raise ContractError("reference does not match optimization run")
                known = [c["sha256"] for c in run["candidates"] if c["status"] == "ok"]
                if target["sha256"] not in known:
                    raise ContractError("candidate is not from optimization run")
                if data.groups & (
                    set(run["calibration"]["groups"]) | set(run["validation"]["groups"])
                ):
                    raise ContractError("held-out groups overlap optimization data")
                prior_hashes = set(run["calibration"]["input_fingerprints"]) | set(
                    run["validation"]["input_fingerprints"]
                )
                prior_ids = set(run["calibration"]["sample_ids"]) | set(
                    run["validation"]["sample_ids"]
                )
                if data.hashes() & prior_hashes or {s["id"] for s in data.samples} & prior_ids:
                    raise ContractError("held-out inputs or IDs overlap optimization data")
            result = {
                "data": data.provenance,
                "reference_sha256": info["sha256"],
                "candidate_sha256": target["sha256"],
                "fidelity": fidelity(
                    outputs(session(args.reference), data),
                    outputs(session(args.model), data),
                    data.samples,
                ),
                "scope": "representation fidelity; no task accuracy claim",
            }
        else:
            result = {
                "package": str(export_ambit(args.model, args.cases, args.out, args.name)),
                "next": "Run the installed Ambit native CLI: ambit validate <package>",
            }
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"kerneloom: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
