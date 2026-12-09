"""Near-duplicate leakage across splits: perceptual hashes for images, MinHash LSH for text."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np

from datagate.checks.base import AuditContext, Detector
from datagate.checks.leakage.common import pair_evidence
from datagate.checks.leakage.pairs import verified_pairs
from datagate.checks.leakage.store import FingerprintStore
from datagate.core.findings import make_finding
from datagate.core.hashing import U64, band_keys, band_slices, popcount64
from datagate.core.models import Evidence, Finding, Scope

TEXT_BANDS, TEXT_ROWS = 12, 5  # P(candidate | J=0.8) ~ 0.99, P(candidate | J=0.2) ~ 0.004
TEXT_BLOCK = 200_000


def _minhash_bands(sig: np.ndarray) -> list[np.ndarray]:
    out = []
    for b in range(TEXT_BANDS):
        cols = sig[:, b * TEXT_ROWS:(b + 1) * TEXT_ROWS].astype(U64)
        key = np.full(len(sig), U64(b), dtype=U64)
        with np.errstate(over="ignore"):
            for j in range(TEXT_ROWS):
                key = (key * U64(0x100000001B3)) ^ cols[:, j]
                key ^= key >> U64(29)
        out.append(key)
    return out


class _NearBase(Detector):
    group = "near_dups"
    rule = ""
    kind = ""

    def __init__(self, store: FingerprintStore, hot_limit: int, thumbnails: bool) -> None:
        self.store = store
        self.hot_limit = hot_limit
        self.thumbnails = thumbnails
        self.stats: dict[str, int] = {}
        self.pairs: tuple[np.ndarray, np.ndarray] | None = None

    def _eligible(self) -> np.ndarray:
        raise NotImplementedError

    def _bands(self, idx: np.ndarray) -> list[np.ndarray]:
        raise NotImplementedError

    def _verifier(self, a_idx: np.ndarray, b_idx: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        raise NotImplementedError

    def _score(self, a: int, b: int) -> tuple[float, str]:
        raise NotImplementedError

    block = 1_000_000

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        st = self.store
        if st.size == 0 or len(st.split_names) < 2:
            return []
        eligible = self._eligible()
        split = st.split.view()
        codes = st.ordered_split_codes()
        per_split = {c: np.nonzero(eligible & (split == c))[0] for c in codes}
        pairs_a: list[np.ndarray] = []
        pairs_b: list[np.ndarray] = []
        hot = 0
        candidates = 0
        for i, ca in enumerate(codes):
            A = per_split[ca]
            if len(A) == 0:
                continue
            bands_a = self._bands(A)
            for cb in codes[i + 1:]:
                B = per_split[cb]
                if len(B) == 0:
                    continue
                ai, bi, h, c = verified_pairs(bands_a, self._bands(B), self.hot_limit, self._verifier(A, B),
                                              self.block)
                hot = max(hot, h)
                candidates += c
                pairs_a.append(A[ai])
                pairs_b.append(B[bi])
        self.stats = {"candidates_examined": candidates, "hot_bucket_skipped": hot}
        if pairs_a:  # every confirmed cross-split pair (store indices), for `datagate fix`
            self.pairs = (np.concatenate(pairs_a), np.concatenate(pairs_b))
        out: list[Finding] = []
        if hot:
            out.append(make_finding(
                "NEAR_DUP_HOT_BUCKET",
                f"{hot} {self.kind} samples fell into very common hash buckets and were skipped for near-duplicate "
                "matching (often blank or constant content)",
                affected_count=hot, total=int(eligible.sum()), details={"hot_bucket_limit": self.hot_limit},
                scope=Scope(column=self.kind),
            ))
        if not pairs_a:
            return out
        pa_all = np.concatenate(pairs_a)
        pb_all = np.concatenate(pairs_b)
        if len(pa_all) == 0:
            return out
        # one entry per affected eval-side sample: keep its best (closest) match
        scored = sorted(((self._score(int(a), int(b)), int(a), int(b)) for a, b in zip(pa_all, pb_all, strict=True)),
                        key=lambda t: (-t[0][0], st.sample_ids[t[2]], st.sample_ids[t[1]]))
        best: dict[int, tuple[int, str]] = {}
        for (_score, detail), a, b in scored:
            if b not in best:
                best[b] = (a, detail)
        by_pair: Counter[str] = Counter()
        for b, (a, _) in best.items():
            by_pair[f"{st.split_of(a)}<->{st.split_of(b)}"] += 1
        cap = ctx.max_evidence
        ordered = sorted(best.items(), key=lambda kv: (-self._score(kv[1][0], kv[0])[0], st.sample_ids[kv[0]]))
        ev: list[Evidence] = [pair_evidence(st, a, b, detail, self.thumbnails) for b, (a, detail) in ordered[:cap]]
        eval_codes = set(codes[1:])
        eval_total = int(sum(len(per_split[c]) for c in eval_codes))
        out.append(make_finding(
            self.rule,
            f"{len(best)} {self.kind} samples are near-duplicates of samples in another split "
            f"({', '.join(f'{k}: {v}' for k, v in sorted(by_pair.items()))})",
            affected_count=len(best), total=eval_total or None, evidence=ev, max_evidence=cap,
            scope=Scope(splits=tuple(sorted({p for k in by_pair for p in k.split('<->')}))),
            details={"by_split_pair": dict(sorted(by_pair.items())), "pairs": len(pa_all), **self.stats,
                     **self._threshold_details()},
        ))
        return out

    def _threshold_details(self) -> dict[str, float]:
        return {}


class ImageNearDuplicateDetector(_NearBase):
    rule = "NEAR_DUP_IMAGE_CROSS_SPLIT"
    rules = ("NEAR_DUP_IMAGE_CROSS_SPLIT", "NEAR_DUP_HOT_BUCKET")
    kind = "image"

    def __init__(self, store: FingerprintStore, hamming: int, hot_limit: int, thumbnails: bool = True) -> None:
        super().__init__(store, hot_limit, thumbnails)
        self.hamming = int(hamming)
        self.dhash_limit = 2 * self.hamming + 2

    def _eligible(self) -> np.ndarray:
        return self.store.has_phash.view()

    def _bands(self, idx: np.ndarray) -> list[np.ndarray]:
        h = self.store.phash.view()[idx]
        return [band_keys(h, off, w) for off, w in band_slices(self.hamming)]

    def _verifier(self, A: np.ndarray, B: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        ph, dh, content = self.store.phash.view(), self.store.dhash.view(), self.store.content.view()

        def verify(ai: np.ndarray, bi: np.ndarray) -> np.ndarray:
            a, b = A[ai], B[bi]
            d_p = popcount64(ph[a] ^ ph[b])
            d_d = popcount64(dh[a] ^ dh[b])
            return (d_p <= self.hamming) & (d_d <= self.dhash_limit) & (content[a] != content[b])

        return verify

    def _score(self, a: int, b: int) -> tuple[float, str]:
        ph, dh = self.store.phash.view(), self.store.dhash.view()
        d_p = int(popcount64(np.array([ph[a] ^ ph[b]], dtype=U64))[0])
        d_d = int(popcount64(np.array([dh[a] ^ dh[b]], dtype=U64))[0])
        return -float(d_p + d_d) / 128.0, f"pHash distance {d_p}/64, dHash distance {d_d}/64"

    def _threshold_details(self) -> dict[str, float]:
        return {"phash_hamming_max": self.hamming, "dhash_hamming_max": self.dhash_limit}


class TextNearDuplicateDetector(_NearBase):
    rule = "NEAR_DUP_TEXT_CROSS_SPLIT"
    rules = ("NEAR_DUP_TEXT_CROSS_SPLIT",)
    kind = "text"
    block = TEXT_BLOCK

    def __init__(self, store: FingerprintStore, jaccard: float, hot_limit: int) -> None:
        super().__init__(store, hot_limit, False)
        self.jaccard = float(jaccard)

    def _eligible(self) -> np.ndarray:
        return self.store.has_minhash.view() & ~self.store.short.view()

    def _bands(self, idx: np.ndarray) -> list[np.ndarray]:
        return _minhash_bands(self.store.minhash.view()[idx])

    def _verifier(self, A: np.ndarray, B: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        sig, content = self.store.minhash.view(), self.store.content.view()

        def verify(ai: np.ndarray, bi: np.ndarray) -> np.ndarray:
            a, b = A[ai], B[bi]
            est = (sig[a] == sig[b]).mean(axis=1)
            return (est >= self.jaccard) & (content[a] != content[b])

        return verify

    def _score(self, a: int, b: int) -> tuple[float, str]:
        sig = self.store.minhash.view()
        est = float((sig[a] == sig[b]).mean())
        return est, f"estimated Jaccard {est:.2f}"

    def _threshold_details(self) -> dict[str, float]:
        return {"jaccard_min": self.jaccard}
