"""Streaming per-loader statistics (bounded memory) computed from normalized batches."""

from __future__ import annotations

from typing import Any

import numpy as np
import xxhash

MAX_UNIQUE_LABELS = 10_000


def channel_axis(shape: tuple[int, ...]) -> int | None:
    if len(shape) != 4:
        return None
    if shape[1] in (1, 3, 4):
        return 1
    if shape[-1] in (1, 3, 4):
        return 3
    return None


class ArrayStats:
    def __init__(self) -> None:
        self.shapes: set[tuple[int, ...]] = set()
        self.dtypes: set[str] = set()
        self.min = np.inf
        self.max = -np.inf
        self.nan = 0
        self.inf = 0
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.ch_axis: int | None = None
        self.ch_count: np.ndarray | None = None
        self.ch_sum: np.ndarray | None = None
        self.ch_sumsq: np.ndarray | None = None
        self.unique: set[float] = set()
        self.unique_overflow = False
        self.negatives: set[float] = set()

    def update(self, a: np.ndarray, *, labels: bool = False) -> None:
        self.dtypes.add(str(a.dtype))
        self.shapes.add(tuple(int(s) for s in a.shape[1:]))
        if a.size == 0:
            return
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        if not np.issubdtype(a.dtype, np.number):
            return
        x = a.astype(np.float64, copy=False)
        finite = np.isfinite(x)
        self.nan += int(np.isnan(x).sum())
        self.inf += int(np.isinf(x).sum())
        xf = x[finite]
        if xf.size:
            self.min = min(self.min, float(np.min(xf)))
            self.max = max(self.max, float(np.max(xf)))
            self.count += int(xf.size)
            self.sum += float(xf.sum())
            self.sumsq += float(np.square(xf).sum())
        if labels:
            if not self.unique_overflow:
                vals = np.unique(xf)
                if len(self.unique) + len(vals) > MAX_UNIQUE_LABELS:
                    self.unique_overflow = True
                else:
                    self.unique.update(float(v) for v in vals)
            self.negatives.update(float(v) for v in np.unique(xf[xf < 0])[:20])
            return
        ax = channel_axis(tuple(a.shape))
        if ax is not None and (self.ch_axis is None or self.ch_axis == ax):
            self.ch_axis = ax
            moved = np.moveaxis(np.where(finite, x, 0.0), ax, -1).reshape(-1, a.shape[ax])
            fin = np.moveaxis(finite, ax, -1).reshape(-1, a.shape[ax])
            c, s, q = fin.sum(axis=0), moved.sum(axis=0), np.square(moved).sum(axis=0)
            if self.ch_sum is None or len(self.ch_sum) != len(s):
                self.ch_count, self.ch_sum, self.ch_sumsq = c.astype(np.float64), s, q
            else:
                assert self.ch_count is not None and self.ch_sumsq is not None
                self.ch_count += c
                self.ch_sum += s
                self.ch_sumsq += q

    def summary(self) -> dict[str, Any]:
        mean = self.sum / self.count if self.count else None
        std = float(np.sqrt(max(self.sumsq / self.count - mean * mean, 0.0))) if self.count and mean is not None else None
        out: dict[str, Any] = {
            "shapes": sorted(list(s) for s in self.shapes), "dtypes": sorted(self.dtypes),
            "min": None if self.min == np.inf else self.min, "max": None if self.max == -np.inf else self.max,
            "nan": self.nan, "inf": self.inf, "count": self.count, "mean": mean, "std": std,
        }
        if self.ch_sum is not None and self.ch_count is not None and self.ch_sumsq is not None:
            cnt = np.maximum(self.ch_count, 1)
            cm = self.ch_sum / cnt
            out["channel_mean"] = [float(v) for v in cm]
            out["channel_std"] = [float(v) for v in np.sqrt(np.maximum(self.ch_sumsq / cnt - cm * cm, 0.0))]
        if self.unique or self.unique_overflow:
            out["unique"] = None if self.unique_overflow else sorted(self.unique)
            out["negatives"] = sorted(self.negatives)
        return out


def batch_hash(inputs: np.ndarray | None, labels: np.ndarray | None) -> str:
    h = xxhash.xxh64()
    for a in (inputs, labels):
        if a is not None:
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
