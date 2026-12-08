"""Vectorized candidate-pair generation (multi-index hashing / LSH band joins) without O(N^2) work."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

PAIR_BLOCK = 1_000_000  # max candidate pairs materialized at once


def band_join(a_keys: np.ndarray, b_keys: np.ndarray, hot_limit: int,
              block: int = PAIR_BLOCK) -> Iterator[tuple[np.ndarray, np.ndarray, int]]:
    """Yield blocks of (a_index, b_index, hot_skipped) for every pair with equal keys.

    Buckets with more than `hot_limit` entries on the `a` side are skipped (and counted), so a
    degenerate key such as the hash of a blank image cannot cause quadratic work.
    """
    if len(a_keys) == 0 or len(b_keys) == 0:
        return
    order = np.argsort(a_keys, kind="stable")
    sorted_a = a_keys[order]
    lo = np.searchsorted(sorted_a, b_keys, side="left")
    hi = np.searchsorted(sorted_a, b_keys, side="right")
    counts = hi - lo
    hot = counts > hot_limit
    hot_skipped = int(hot.sum())
    counts = np.where(hot, 0, counts)
    b_idx_all = np.nonzero(counts)[0]
    if len(b_idx_all) == 0:
        if hot_skipped:
            yield np.empty(0, np.int64), np.empty(0, np.int64), hot_skipped
        return
    csum = np.cumsum(counts[b_idx_all])
    start = 0
    first = True
    while start < len(b_idx_all):
        base = csum[start - 1] if start else 0
        end = int(np.searchsorted(csum, base + block, side="right"))
        end = max(end, start + 1)
        sel = b_idx_all[start:end]
        c = counts[sel]
        total = int(c.sum())
        b_rep = np.repeat(sel, c)
        offsets = np.arange(total) - np.repeat(np.cumsum(c) - c, c)
        a_pos = np.repeat(lo[sel], c) + offsets
        yield order[a_pos].astype(np.int64), b_rep.astype(np.int64), (hot_skipped if first else 0)
        first = False
        start = end


def verified_pairs(bands_a: list[np.ndarray], bands_b: list[np.ndarray], hot_limit: int,
                   verify: Callable[[np.ndarray, np.ndarray], np.ndarray],
                   block: int = PAIR_BLOCK) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Union of band candidates, filtered by `verify(a_idx, b_idx) -> bool mask`, deduplicated.

    Returns (a_idx, b_idx, hot_skipped, candidates_examined).
    """
    keys: list[np.ndarray] = []
    nb = max(1, max((len(b) for b in bands_b), default=1))
    hot_total = 0
    candidates = 0
    for ka, kb in zip(bands_a, bands_b, strict=True):
        for ai, bi, hot in band_join(ka, kb, hot_limit, block):
            hot_total = max(hot_total, hot)
            candidates += len(ai)
            if len(ai) == 0:
                continue
            ok = verify(ai, bi)
            if ok.any():
                keys.append(ai[ok] * nb + bi[ok])
    if not keys:
        return np.empty(0, np.int64), np.empty(0, np.int64), hot_total, candidates
    uniq = np.unique(np.concatenate(keys))
    return uniq // nb, uniq % nb, hot_total, candidates
