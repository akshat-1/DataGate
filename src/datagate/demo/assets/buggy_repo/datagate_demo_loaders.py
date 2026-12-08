"""Numpy-only DataLoader stand-ins for `datagate demo` (no torch needed).

Bugs: the validation loader normalizes twice and yields one batch containing NaN.
"""

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class ArrayLoader:
    def __init__(self, n_batches: int, seed: int, normalize_times: int, nan_batch: int | None = None):
        self.n_batches, self.seed, self.normalize_times, self.nan_batch = n_batches, seed, normalize_times, nan_batch

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for b in range(self.n_batches):
            x = rng.random((8, 3, 16, 16), dtype=np.float32)
            for _ in range(self.normalize_times):
                x = (x - MEAN) / STD
            if b == self.nan_batch:
                x[3, 1, 4, 4] = np.nan
            yield x, rng.integers(0, 2, 8)


def get_loaders():
    return {"train": ArrayLoader(6, seed=0, normalize_times=1),
            "val": ArrayLoader(4, seed=1, normalize_times=2, nan_batch=2)}
