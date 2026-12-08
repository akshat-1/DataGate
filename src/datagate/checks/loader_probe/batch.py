"""Batch normalization: turn whatever a loader yields into (inputs, labels) numpy arrays.

Works with torch tensors (duck-typed, no torch import needed), numpy arrays, tuples/lists and dicts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

INPUT_KEYS = ("pixel_values", "image", "images", "img", "input", "inputs", "x", "input_ids", "data", "features")
LABEL_KEYS = ("label", "labels", "target", "targets", "y", "class", "cls")


def to_numpy(x: Any) -> np.ndarray | None:
    if x is None:
        return None
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        t = x.detach().cpu()
        if str(getattr(t, "dtype", "")) in ("torch.bfloat16", "torch.float16"):
            t = t.float()
        return np.asarray(t.numpy())
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (int, float, bool, np.number)):
        return np.asarray([x])
    if isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float, bool, np.number)) for v in x):
        return np.asarray(x)
    if isinstance(x, (list, tuple)) and x and all(hasattr(v, "shape") for v in x):
        arrs = [to_numpy(v) for v in x]
        if all(a is not None for a in arrs) and len({a.shape for a in arrs if a is not None}) == 1:
            return np.stack([a for a in arrs if a is not None])
    return None


def split_batch(batch: Any) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Return (inputs, labels, layout) where layout describes how the batch was interpreted."""
    if isinstance(batch, dict):
        keys = list(batch)
        lower = {str(k).lower(): k for k in keys}
        lk = next((lower[k] for k in LABEL_KEYS if k in lower), None)
        ik = next((lower[k] for k in INPUT_KEYS if k in lower), None)
        if ik is None:
            ik = next((k for k in keys if k != lk and to_numpy(batch[k]) is not None), None)
        return (to_numpy(batch[ik]) if ik is not None else None,
                to_numpy(batch[lk]) if lk is not None else None, f"dict[{ik!r}, {lk!r}]")
    if isinstance(batch, (tuple, list)):
        if len(batch) >= 2:
            first = batch[0]
            if isinstance(first, dict):
                inp, _, _ = split_batch(first)
            else:
                inp = to_numpy(first)
            return inp, to_numpy(batch[1]), f"tuple[{len(batch)}]"
        if len(batch) == 1:
            return to_numpy(batch[0]), None, "tuple[1]"
    arr = to_numpy(batch)
    return arr, None, "tensor"
