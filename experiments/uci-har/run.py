"""Reproduce a bounded real-data case study. No pretrained or SOTA claim.

Run from the repository root:
  uv run --with scikit-learn==1.8.0 python experiments/uci-har/run.py --out artifacts/uci-har-run
"""

import argparse
import hashlib
import io
import json
import platform
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import scipy
import sklearn
import threadpoolctl
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from kerneloom import __version__
from kerneloom.calibration import Reader, select
from kerneloom.contracts import Dataset, inspect_model, session, sha256, write_json
from kerneloom.engine import Settings, optimize
from kerneloom.evaluation import evaluate

URL = "https://archive.ics.uci.edu/static/public/240/human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip"
CHECKSUM = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
SEED = 42
CALIBRATION_SUBJECTS = {25, 26, 27}
VALIDATION_SUBJECTS = {28, 29, 30}


def data(cache):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "uci-har.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read(70 * 1024**2)
        if hashlib.sha256(payload).hexdigest() != CHECKSUM:
            raise ValueError("UCI archive checksum differs; inspect source before continuing")
        archive.write_bytes(payload)
    if sha256(archive) != CHECKSUM:
        raise ValueError("cached archive checksum differs")
    with (
        zipfile.ZipFile(archive) as outer,
        zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner,
    ):

        def array(split, field, dtype):
            path = f"UCI HAR Dataset/{split}/{field}_{split}.txt"
            return np.loadtxt(io.BytesIO(inner.read(path)), dtype=dtype)

        return {
            split: (
                array(split, "X", np.float32),
                array(split, "y", np.int64),
                array(split, "subject", np.int64),
            )
            for split in ("train", "test")
        }


def export(model, path):
    nodes, tensors = [], []
    source = "features"
    for i, (weight, bias) in enumerate(zip(model.coefs_, model.intercepts_, strict=True)):
        tensors.extend(
            [numpy_helper.from_array(weight, f"w{i}"), numpy_helper.from_array(bias, f"b{i}")]
        )
        nodes.extend(
            [
                helper.make_node("MatMul", [source, f"w{i}"], [f"mm{i}"], name=f"linear{i}"),
                helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"add{i}"], name=f"bias{i}"),
            ]
        )
        source = f"add{i}"
        if i < len(model.coefs_) - 1:
            nodes.append(helper.make_node("Relu", [source], [f"relu{i}"], name=f"relu{i}"))
            source = f"relu{i}"
    nodes.append(helper.make_node("Softmax", [source], ["values"], axis=1, name="probabilities"))
    tensors.append(numpy_helper.from_array(np.array([True]), "valid"))
    graph = helper.make_graph(
        nodes,
        "uci-har-mlp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 561])],
        [
            helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 6]),
            helper.make_tensor_value_info("valid", TensorProto.BOOL, [1]),
        ],
        initializer=tensors,
    )
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    result.ir_version = 10
    onnx.checker.check_model(result)
    onnx.save(result, path)


def dataset(root, name, x, y, subjects, original_ids):
    np.savez(root / f"{name}.npz", features=x[:, None, :])
    write_json(
        root / f"{name}.json",
        {
            "version": 1,
            "arrays": f"{name}.npz",
            "samples": [
                {
                    "id": f"{name}-{int(index)}",
                    "group": f"subject-{int(subject)}",
                    "condition": f"activity-{int(label)}",
                }
                for index, subject, label in zip(original_ids, subjects, y, strict=True)
            ],
        },
    )
    return root / f"{name}.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/uci-har-cache"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists; use a fresh directory")
    args.out.mkdir(parents=True)
    raw = data(args.cache)
    x, y, subjects = raw["train"]
    test_x, test_y, test_subjects = raw["test"]
    masks = {
        "calibration": np.isin(subjects, list(CALIBRATION_SUBJECTS)),
        "validation": np.isin(subjects, list(VALIDATION_SUBJECTS)),
        "training": ~np.isin(subjects, list(CALIBRATION_SUBJECTS | VALIDATION_SUBJECTS)),
    }
    groups = {name: sorted(map(int, np.unique(subjects[mask]))) for name, mask in masks.items()}
    groups["test"] = sorted(map(int, np.unique(test_subjects)))
    for left, a in groups.items():
        for right, b in groups.items():
            if left != right:
                assert not set(a) & set(b)
    split_counts = {name: int(mask.sum()) for name, mask in masks.items()}
    split_counts["test"] = len(test_y)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=40,
        batch_size=128,
        random_state=SEED,
        early_stopping=False,
        tol=0,
        learning_rate_init=0.001,
        n_iter_no_change=41,
    )
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            model.fit(x[masks["training"]], y[masks["training"]])
        training_seconds = time.perf_counter() - start
        graph = args.out / "reference.onnx"
        export(model, graph)
        manifests = {}
        for split in ("calibration", "validation"):
            mask = masks[split]
            manifests[split] = dataset(
                args.out, split, x[mask], y[mask], subjects[mask], np.where(mask)[0]
            )
        manifests["test"] = dataset(
            args.out, "test", test_x, test_y, test_subjects, np.arange(len(test_y))
        )
        labels_path = args.out / "test_labels.json"
        write_json(
            labels_path,
            {
                "version": 1,
                "labels": {f"test-{i}": [int(label) - 1] for i, label in enumerate(test_y)},
            },
        )
        config = Settings(
            calibration_count=64,
            seed=SEED,
            max_candidates=6,
            repeats=500,
            warmup=50,
            objective="size",
            max_relative_l2=0.1,
            min_cosine=0.99,
        )
        print("Training complete; optimizing without access to test data", flush=True)
        report = optimize(
            graph,
            manifests["calibration"],
            manifests["validation"],
            args.out / "optimization",
            config,
        )
        # Matched preprocessing, calibration sampler, dtype and operator settings.
        # Direct ORT remains a required baseline; Kerneloom uses that same backend.
        prepared = args.out / "prepared.onnx"
        quant_pre_process(graph, prepared, skip_optimization=True, skip_symbolic_shape=True)
        quantize_dynamic(
            prepared,
            args.out / "ort_dynamic.onnx",
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        cal = Dataset(manifests["calibration"], inspect_model(graph)["inputs"])
        indices = select(cal, 64, SEED, "random")
        quantize_static(
            prepared,
            args.out / "ort_static.onnx",
            Reader(cal, indices),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm", "Conv"],
        )
        paths = {
            "ort_fp32": graph,
            "ort_dynamic_int8": args.out / "ort_dynamic.onnx",
            "ort_static_random_int8": args.out / "ort_static.onnx",
        }
        if report["selected"]:
            paths["kerneloom_selected"] = args.out / "optimization" / "selected.onnx"
        sessions = {name: session(path, threads=1) for name, path in paths.items()}
        functions = {"sklearn_fp32": model.predict_proba}
        functions.update(
            {
                name: (lambda features, sess=sess: sess.run(["values"], {"features": features})[0])
                for name, sess in sessions.items()
            }
        )
        probabilities = {
            name: np.concatenate([fn(row[None, :]) for row in test_x])
            for name, fn in functions.items()
        }
        parity = float(np.max(np.abs(probabilities["sklearn_fp32"] - probabilities["ort_fp32"])))
        if parity > 1e-5:
            raise ValueError(f"reference conversion parity failed: {parity}")
        results = {}
        for name, proba in probabilities.items():
            predicted = model.classes_[np.argmax(proba, axis=1)]
            results[name] = {
                "accuracy": float(accuracy_score(test_y, predicted)),
                "macro_f1": float(f1_score(test_y, predicted, average="macro")),
                "test_examples": len(test_y),
                "timing_rounds": [],
            }
            if name in paths:
                results[name].update(
                    model_bytes=paths[name].stat().st_size, sha256=sha256(paths[name])
                )
                evaluation = evaluate(
                    graph,
                    paths[name],
                    manifests["test"],
                    args.out / "optimization" if name == "kerneloom_selected" else None,
                    labels=labels_path,
                    classification_output="values",
                )
                results[name]["test_fidelity"] = evaluation["fidelity"]
                results[name]["task"] = evaluation["task"]
                for metric in ("accuracy", "macro_f1"):
                    if not np.isclose(
                        evaluation["task"]["candidate"][metric],
                        results[name][metric],
                        atol=1e-12,
                        rtol=0,
                    ):
                        raise ValueError(f"Kerneloom/sklearn {metric} mismatch")
            else:
                results[name].update(
                    model_bytes=None,
                    parameter_bytes=sum(a.nbytes for a in [*model.coefs_, *model.intercepts_]),
                )
        # Rotate backend order over five rounds to reduce systematic order bias.
        rng = np.random.default_rng(SEED)
        for _ in range(5):
            for name in rng.permutation(list(functions)):
                fn = functions[name]
                for i in range(100):
                    fn(test_x[i : i + 1])
                durations = []
                for i in range(1000):
                    row = test_x[i : i + 1]
                    start = time.perf_counter_ns()
                    fn(row)
                    durations.append((time.perf_counter_ns() - start) / 1e6)
                results[name]["timing_rounds"].append(
                    {
                        "p50_ms": float(np.median(durations)),
                        "p95_ms": float(np.percentile(durations, 95)),
                    }
                )
        for row in results.values():
            row["median_p50_ms"] = float(np.median([r["p50_ms"] for r in row["timing_rounds"]]))
            row["median_p95_ms"] = float(np.median([r["p95_ms"] for r in row["timing_rounds"]]))
        output = {
            "schema_version": 1,
            "experiment": "uci-har-feature-mlp",
            "seed": SEED,
            "dataset": {
                "url": URL,
                "sha256": CHECKSUM,
                "doi": "10.24432/C54S4K",
                "license": "CC-BY-4.0",
                "features": 561,
                "classes": model.classes_.tolist(),
                "subjects": groups,
                "samples": split_counts,
            },
            "training": {
                "architecture": [561, 64, 32, 6],
                "epochs": model.n_iter_,
                "seconds": training_seconds,
                "warnings": [str(w.message) for w in observed],
                "hyperparameter_search": False,
                "early_stopping": False,
                "preprocessing": "Published UCI precomputed features; no fitted scaling or raw frontend",
            },
            "reference_probability_max_absolute_error": parity,
            "selection": {
                "objective": "size",
                "max_relative_l2": 0.1,
                "min_cosine": 0.99,
                "selected": report["selected"],
                "status": report["status"],
                "candidate_count": len(report["candidates"]),
                "candidates": [
                    {
                        k: c[k]
                        for k in (
                            "name",
                            "status",
                            "quality_pass",
                            "error",
                            "size_bytes",
                            "fidelity",
                        )
                        if k in c
                    }
                    for c in report["candidates"]
                ],
            },
            "timing": {
                "threads": 1,
                "warmup_per_round": 100,
                "repeats_per_round": 1000,
                "rounds": 5,
                "backend_order": "seeded shuffle per round",
                "batch_size": 1,
                "scope": "Python inference API including outputs; excludes loading and 561-feature extraction",
                "isolation": "same process; no competing-load or CPU-frequency control",
            },
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
                "sklearn": sklearn.__version__,
                "scipy": scipy.__version__,
                "threadpoolctl": threadpoolctl.__version__,
                "kerneloom": __version__,
                "threadpools": [
                    {k: v for k, v in pool.items() if k != "filepath"} for pool in threadpool_info()
                ],
            },
            "results": results,
            "limitations": [
                "Single trained feature-based classifier, not a foundation model or pretrained adapter.",
                "Single training seed; no confidence interval or robustness benchmark.",
                "Kerneloom and direct INT8 baselines share ONNX Runtime quantization.",
                "Test task metrics are reported after selection; selection uses validation fidelity only.",
                "Published features exclude raw-sensor frontend cost from all timings.",
            ],
        }
        write_json(args.out / "results.json", output)
        print(
            json.dumps(
                {
                    "selected": report["selected"],
                    "results": {
                        k: {
                            j: v[j]
                            for j in ("accuracy", "macro_f1", "model_bytes", "median_p50_ms")
                        }
                        for k, v in results.items()
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
