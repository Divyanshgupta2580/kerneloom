"""Explicit supervised evaluation; embeddings are never implicitly class scores."""

import numpy as np

from .contracts import ContractError, read_json, sha256

# Bound aggregate dense confusion output (reference/candidate, overall/conditions).
MAX_CONFUSION_CELLS = 1 << 20


def classification(reference, candidate, samples, labels_path, output):
    """Evaluate [batch, class] logits/probabilities with an explicit label manifest."""
    obj = read_json(labels_path)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"version", "labels"}
        or type(obj["version"]) is not int
        or obj["version"] != 1
        or not isinstance(obj["labels"], dict)
    ):
        raise ContractError("labels require version: 1 and a labels object keyed by sample ID")
    labels = obj["labels"]
    if set(labels) != {s["id"] for s in samples}:
        raise ContractError("label IDs must exactly match evaluation sample IDs")
    if not samples or len(reference) != len(samples) or len(candidate) != len(samples):
        raise ContractError("classification sample counts differ or are empty")
    targets, ref_predictions, predictions, conditions = [], [], [], []
    classes = None
    condition_count = len({s["condition"] for s in samples})
    for a, b, sample in zip(reference, candidate, samples, strict=True):
        if output not in a or output not in b:
            raise ContractError(f"classification output not found: {output}")
        x, y = a[output], b[output]
        if (
            x.ndim != 2
            or y.shape != x.shape
            or x.shape[0] < 1
            or x.shape[1] < 2
            or x.dtype.kind != "f"
            or y.dtype.kind != "f"
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ContractError("classification requires finite float scores [batch, classes>=2]")
        if classes is not None and classes != x.shape[1]:
            raise ContractError("class dimension changed across samples")
        classes = x.shape[1]
        if classes * classes * 2 * (1 + condition_count) > MAX_CONFUSION_CELLS:
            raise ContractError(
                "classification confusion matrices exceed the 1048576-cell output budget; "
                "reduce class count or evaluate conditions in separate runs"
            )
        truth = labels[sample["id"]]
        if (
            not isinstance(truth, list)
            or len(truth) != x.shape[0]
            or any(type(v) is not int or not 0 <= v < classes for v in truth)
        ):
            raise ContractError("each label must be a batch-length list of integer class indices")
        targets.extend(truth)
        ref_predictions.extend(np.argmax(x, axis=1).tolist())
        predictions.extend(np.argmax(y, axis=1).tolist())
        conditions.extend([sample["condition"]] * len(truth))
    truth = np.asarray(targets)
    ref_pred, pred = np.asarray(ref_predictions), np.asarray(predictions)

    def score(actual, predicted):
        matrix = np.zeros((classes, classes), dtype=np.int64)
        np.add.at(matrix, (actual, predicted), 1)
        tp = matrix.diagonal()
        denom = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2.0 * tp, denom, out=np.zeros(classes), where=denom != 0)
        return {
            "examples": int(actual.size),
            "accuracy": float(np.mean(actual == predicted)),
            "macro_f1": float(f1.mean()),
            "per_class_f1": f1.tolist(),
            "support": matrix.sum(axis=1).tolist(),
            "confusion_matrix": matrix.tolist(),
        }

    ref, cand = score(truth, ref_pred), score(truth, pred)
    return {
        "type": "classification",
        "output": output,
        "labels_sha256": sha256(labels_path),
        "class_count": classes,
        "reference": ref,
        "candidate": cand,
        "accuracy_delta": cand["accuracy"] - ref["accuracy"],
        "macro_f1_delta": cand["macro_f1"] - ref["macro_f1"],
        "prediction_agreement": float(np.mean(ref_pred == pred)),
        "by_condition": {
            condition: {
                "reference": score(
                    truth[np.array(conditions) == condition],
                    ref_pred[np.array(conditions) == condition],
                ),
                "candidate": score(
                    truth[np.array(conditions) == condition],
                    pred[np.array(conditions) == condition],
                ),
            }
            for condition in sorted(set(conditions))
        },
        "convention": "argmax class-index order; ties choose first; macro F1 over all output classes; zero denominator -> 0; confusion rows=true, columns=predicted; all batch rows included",
    }
