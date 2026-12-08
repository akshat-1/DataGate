"""Near-duplicate matching scales sub-quadratically: 20k image hashes and 50k text signatures."""

import time

import numpy as np

from datagate.checks.base import AuditContext
from datagate.checks.leakage.near import ImageNearDuplicateDetector, TextNearDuplicateDetector
from datagate.checks.leakage.store import FingerprintStore
from datagate.core.records import Modality


def _fill(store: FingerprintStore, n: int, eval_share: float, rng: np.random.RandomState):
    n_eval = int(n * eval_share)
    store.modality = Modality.IMAGE
    store.sample_ids = [f"s{i}" for i in range(n)]
    store.code_split("train")
    store.code_split("val")
    store.split.extend(np.r_[np.zeros(n - n_eval, np.int16), np.ones(n_eval, np.int16)])
    store.label.extend(np.zeros(n, np.int32))
    store.content.extend(rng.randint(1, 2**62, n, dtype=np.int64).astype(np.uint64))
    store.valid.extend(np.ones(n, bool))
    store.short.extend(np.zeros(n, bool))
    return n_eval


def _flip_bits(h: np.uint64, k: int, rng: np.random.RandomState) -> np.uint64:
    for b in rng.choice(64, k, replace=False):
        h ^= np.uint64(1) << np.uint64(int(b))
    return h


def test_image_near_dup_20k_is_subquadratic(cfg_factory):
    rng = np.random.RandomState(0)
    n = 20_000
    st = FingerprintStore()
    n_eval = _fill(st, n, 0.2, rng)
    ph = rng.randint(0, 2**63, n, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)
    dh = rng.randint(0, 2**63, n, dtype=np.int64).astype(np.uint64)
    planted = list(range(n - n_eval, n - n_eval + 50))
    for j, i in enumerate(planted):  # eval sample i ~ train sample j with 4 flipped bits
        ph[i] = _flip_bits(ph[j], 4, rng)
        dh[i] = _flip_bits(dh[j], 3, rng)
    st.phash.extend(ph)
    st.dhash.extend(dh)
    st.has_phash.extend(np.ones(n, bool))
    det = ImageNearDuplicateDetector(st, hamming=6, hot_limit=1000, thumbnails=False)
    t = time.perf_counter()
    out = det.finalize(AuditContext(cfg=cfg_factory(), split_counts={"train": n - n_eval, "val": n_eval}))
    elapsed = time.perf_counter() - t
    f = next(x for x in out if x.rule_code == "NEAR_DUP_IMAGE_CROSS_SPLIT")
    assert f.affected_count == 50
    assert det.stats["candidates_examined"] < 0.05 * (n - n_eval) * n_eval  # far below all-pairs
    assert elapsed < 30


def test_text_near_dup_50k_is_subquadratic(cfg_factory):
    rng = np.random.RandomState(1)
    n = 50_000
    st = FingerprintStore()
    n_eval = _fill(st, n, 0.2, rng)
    st.modality = Modality.TEXT
    # background: unrelated documents still share ~10% of MinHash slots with a common "vocabulary" value
    sig = rng.randint(0, 2**31, (n, 64)).astype(np.uint32)
    common = rng.randint(0, 2**31, 64).astype(np.uint32)
    shared = rng.random_sample((n, 64)) < 0.1
    sig[shared] = np.broadcast_to(common, (n, 64))[shared]
    planted = list(range(n - n_eval, n - n_eval + 40))
    for j, i in enumerate(planted):  # ~90% of slots agree with a train document
        keep = rng.random_sample(64) < 0.9
        sig[i] = np.where(keep, sig[j], sig[i])
    st.minhash.extend(sig)
    st.has_minhash.extend(np.ones(n, bool))
    det = TextNearDuplicateDetector(st, jaccard=0.8, hot_limit=1000)
    t = time.perf_counter()
    out = det.finalize(AuditContext(cfg=cfg_factory(), split_counts={"train": n - n_eval, "val": n_eval}))
    elapsed = time.perf_counter() - t
    f = next(x for x in out if x.rule_code == "NEAR_DUP_TEXT_CROSS_SPLIT")
    assert 36 <= f.affected_count <= 40  # LSH recall at J=0.9 is ~1; sampling noise may drop a pair
    assert det.stats["candidates_examined"] < 0.01 * (n - n_eval) * n_eval
    assert elapsed < 30
