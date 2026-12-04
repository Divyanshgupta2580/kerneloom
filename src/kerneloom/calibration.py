"""Deterministic coverage sampling from observed input properties, not labels."""

import numpy as np
from onnxruntime.quantization import CalibrationDataReader

from .contracts import ContractError


def select(dataset, count, seed=0, strategy="stratified"):
    if type(count) is not int or count < 1:
        raise ContractError("calibration count must be positive")
    if strategy not in ("random", "stratified"):
        raise ContractError("unknown calibration strategy")
    n = len(dataset.samples)
    count = min(count, n)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n).tolist()
    if strategy == "random":
        return order[:count]
    scores = []
    for i in range(n):
        values = [
            a[i].astype(np.float64).ravel() for a in dataset.arrays.values() if a.dtype.kind == "f"
        ]
        x = np.concatenate(values) if values else np.zeros(1)
        masks = [a[i].ravel() for a in dataset.arrays.values() if a.dtype == bool]
        coverage = float(np.concatenate(masks).mean()) if masks else 1.0
        scores.append((float(np.sqrt(np.mean(x * x))), coverage))
    cuts = np.quantile([s[0] for s in scores], [0.25, 0.5, 0.75])
    buckets = {}
    for i in order:
        rms, coverage = scores[i]
        key = (int(np.searchsorted(cuts, rms)), min(int(coverage * 4), 3))
        buckets.setdefault(key, []).append(i)
    # Balanced round-robin across observed amplitude/coverage strata.
    chosen = []
    while len(chosen) < count:
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < count:
                chosen.append(buckets[key].pop())
    return chosen


class Reader(CalibrationDataReader):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices
        self.rewind()

    def get_next(self):
        index = next(self.iterator, None)
        return None if index is None else self.dataset.feed(index)

    def rewind(self):
        self.iterator = iter(self.indices)
