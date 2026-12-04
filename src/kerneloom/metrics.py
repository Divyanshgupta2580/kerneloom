"""Representation fidelity, not an unearned claim of task accuracy."""

import time

import numpy as np

from .contracts import ContractError, run_session


def outputs(sess, dataset):
    names = [x.name for x in sess.get_outputs()]
    rows = []
    for i in range(len(dataset.samples)):
        values = run_session(sess, dataset.feed(i))
        if any(not np.isfinite(v).all() for v in values):
            raise ContractError("model produced non-finite outputs")
        rows.append(dict(zip(names, values, strict=True)))
    return rows


def fidelity(reference, candidate, samples):
    if len(reference) != len(candidate) or len(reference) != len(samples):
        raise ContractError("output sample counts differ")
    if not samples:
        raise ContractError("at least one output sample is required")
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
            # The first axis is batch: never let a large, accurate row hide a
            # collapsed small row in the same invocation.
            if not a.ndim or not a.size:
                raise ContractError("float outputs must be nonempty batched tensors")
            x = a.astype(np.float64).reshape(a.shape[0], -1)
            y = b.astype(np.float64).reshape(b.shape[0], -1)
            for xr, yr in zip(x, y, strict=True):
                nx, ny = np.linalg.norm(xr), np.linalg.norm(yr)
                errors.append(float(np.linalg.norm(xr - yr) / max(nx, 1e-8)))
                cosine = (
                    (1.0 if nx == ny == 0 else 0.0) if nx * ny == 0 else np.dot(xr, yr) / (nx * ny)
                )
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
        run_session(sess, feeds[i % len(feeds)])
    elapsed = []
    for i in range(repeats):
        start = time.perf_counter_ns()
        run_session(sess, feeds[i % len(feeds)])
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "repeats": repeats,
        "warmup": warmup,
        "scope": "ORT session.run including output allocation; excludes preprocessing and loading",
    }
