"""Feature matrix for tabular label-noise / shift analyses: standardized numerics + one-hot categoricals."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

MAX_CATEGORIES = 50


def feature_matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), []
    cols = sorted({c for r in rows for c in r})
    blocks: list[np.ndarray] = []
    names: list[str] = []
    for c in cols:
        vals = [r.get(c) for r in rows]
        nums = [_num(v) for v in vals]
        present = [v for v in vals if v is not None]
        if present and all(n is not None or v is None for n, v in zip(nums, vals, strict=True)) \
                and not all(isinstance(v, str) for v in present):
            arr = np.array([math.nan if n is None else n for n in nums], dtype=np.float64)
            finite = np.isfinite(arr)
            if finite.sum() < 2:
                continue
            mu, sd = float(arr[finite].mean()), float(arr[finite].std())
            if sd <= 0:
                continue
            arr = np.where(finite, (arr - mu) / sd, 0.0)
            blocks.append(np.clip(arr, -10, 10)[:, None])
            names.append(c)
        else:
            counts = Counter(str(v) for v in present)
            if not 1 < len(counts) <= MAX_CATEGORIES:
                continue
            cats = sorted(counts)
            pos = {k: i for i, k in enumerate(cats)}
            oh = np.zeros((len(rows), len(cats)))
            for i, v in enumerate(vals):
                if v is not None:
                    oh[i, pos[str(v)]] = 1.0
            blocks.append(oh)
            names.extend(f"{c}={k}" for k in cats)
    if not blocks:
        return np.zeros((len(rows), 0), dtype=np.float32), []
    return np.hstack(blocks).astype(np.float32), names


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None
