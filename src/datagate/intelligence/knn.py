"""Blocked exact cosine k-nearest-neighbour search (BLAS matmul; inputs are L2-normalized float32)."""

from __future__ import annotations

import numpy as np

BLOCK = 1024


def topk_cosine(queries: np.ndarray, refs: np.ndarray, k: int, *, self_idx: np.ndarray | None = None,
                block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Return (similarities, indices), each [n_queries, k], sorted by descending similarity.

    `self_idx[i]` is the row of `refs` that *is* query i (excluded), for leave-one-out scores.
    """
    nq, nr = len(queries), len(refs)
    k = max(0, min(k, nr - (1 if self_idx is not None else 0)))
    sims = np.full((nq, k), -np.inf, dtype=np.float32)
    idx = np.zeros((nq, k), dtype=np.int64)
    if k == 0 or nq == 0:
        return sims, idx
    r = np.ascontiguousarray(refs, dtype=np.float32)
    for s in range(0, nq, block):
        q = np.ascontiguousarray(queries[s:s + block], dtype=np.float32)
        m = q @ r.T
        if self_idx is not None:
            rows = np.arange(len(q))
            m[rows, self_idx[s:s + block]] = -np.inf
        # k == 1: argmax is ~30x cheaper than a partition over every reference column
        part = m.argmax(axis=1)[:, None] if k == 1 else np.argpartition(m, nr - k, axis=1)[:, nr - k:]
        vals = np.take_along_axis(m, part, axis=1)
        order = np.argsort(-vals, axis=1, kind="stable")
        sims[s:s + len(q)] = np.take_along_axis(vals, order, axis=1)
        idx[s:s + len(q)] = np.take_along_axis(part, order, axis=1)
    return sims, idx
