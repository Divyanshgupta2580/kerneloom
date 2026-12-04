"""Representation fidelity, not an unearned claim of task accuracy."""

import time

import numpy as np

from .contracts import ContractError


def outputs(sess, dataset):
    names = [x.name for x in sess.get_outputs()]
    rows = []
    for i in range(len(dataset.samples)):
        values = sess.run(None, dataset.feed(i))
        if any(not np.isfinite(v).all() for v in values):
            raise ContractError("model produced non-finite outputs")
        rows.append(dict(zip(names, values, strict=True)))
    return rows


def fidelity(reference, candidate, samples):
    if len(reference) != len(candidate) or len(reference) != len(samples):
        raise ContractError("output sample counts differ")
    records = []
    for ref, cand, sample in zip(reference, candidate, samples, strict=True):
        if ref.keys() != cand.keys():
            raise ContractError("output bindings changed")
        errors, cosines = [], []
        exact = True
        for name, a in ref.items():
            b = cand[name]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ContractError("output shape or dtype changed")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ContractError("non-finite output")
            if a.dtype.kind != "f":
                exact &= np.array_equal(a, b)
                continue
            # Every float binding must pass: validity does not hide output corruption.
            x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
            errors.append(float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-8)))
            nx, ny = np.linalg.norm(x), np.linalg.norm(y)
            cosine = (1.0 if nx == ny == 0 else 0.0) if nx * ny == 0 else np.dot(x, y) / (nx * ny)
            cosines.append(float(np.clip(cosine, -1, 1)))
        if not errors:
            raise ContractError("at least one float output is required for optimization")
        records.append(
            {
                "condition": sample["condition"],
                "relative_l2": max(errors),
                "cosine": min(cosines),
                "exact_outputs_match": bool(exact),
            }
        )

    def summarize(rows):
        return {
            "max_relative_l2": max(r["relative_l2"] for r in rows),
            "min_cosine": min(r["cosine"] for r in rows),
            "mean_cosine": float(np.mean([r["cosine"] for r in rows])),
            "exact_outputs_match": all(r["exact_outputs_match"] for r in rows),
            "samples": len(rows),
        }

    return {
        **summarize(records),
        "by_condition": {
            c: summarize([r for r in records if r["condition"] == c])
            for c in sorted({s["condition"] for s in samples})
        },
    }


def benchmark(sess, dataset, repeats=100, warmup=10):
    feeds = [dataset.feed(i) for i in range(len(dataset.samples))]
    for i in range(warmup):
        sess.run(None, feeds[i % len(feeds)])
    elapsed = []
    for i in range(repeats):
        start = time.perf_counter_ns()
        sess.run(None, feeds[i % len(feeds)])
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "repeats": repeats,
        "warmup": warmup,
        "scope": "ORT session.run including output allocation; excludes preprocessing and loading",
    }
