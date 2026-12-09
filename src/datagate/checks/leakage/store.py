"""Compact per-sample fingerprint store shared by the leakage detectors (one streaming pass)."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image

from datagate.checks.base import AuditContext, Detector
from datagate.connectors.layout import order_splits
from datagate.core.features import ImageInfo, TextPrint
from datagate.core.hashing import row_hashes
from datagate.core.models import Finding
from datagate.core.records import Modality, PayloadRef, SampleChunk

NO_LABEL = -1
MISSING_HASH = np.uint64(0)


class _Grow:
    """Append-only numpy column (amortized doubling)."""

    def __init__(self, dtype: Any, width: int = 0) -> None:
        self.dtype = dtype
        self.width = width
        shape = (1024, width) if width else (1024,)
        self.buf = np.zeros(shape, dtype=dtype)
        self.n = 0

    def extend(self, values: np.ndarray) -> None:
        k = len(values)
        if self.n + k > len(self.buf):
            cap = max(len(self.buf) * 2, self.n + k)
            new = np.zeros((cap, self.width) if self.width else (cap,), dtype=self.dtype)
            new[: self.n] = self.buf[: self.n]
            self.buf = new
        self.buf[self.n: self.n + k] = values
        self.n += k

    def view(self) -> np.ndarray:
        return self.buf[: self.n]


ENTROPY_MAX_DISTINCT = 8192  # value counts per column and split stop growing past this many distinct values


class ColumnCounts:
    """Value counts of one feature column within one split, for estimating chance row collisions."""

    __slots__ = ("counts", "frozen", "rows", "values")

    def __init__(self) -> None:
        self.values = np.zeros(0, dtype=np.uint64)
        self.counts = np.zeros(0, dtype=np.int64)
        self.rows = 0
        self.frozen = False

    def add(self, values: np.ndarray) -> None:
        if self.frozen or len(values) == 0:
            return
        u, c = np.unique(values, return_counts=True)
        merged, inv = np.unique(np.concatenate((self.values, u)), return_inverse=True)
        self.counts = np.bincount(inv, weights=np.concatenate((self.counts, c)), minlength=len(merged)).astype(np.int64)
        self.values = merged
        self.rows += len(values)
        self.frozen = len(merged) > ENTROPY_MAX_DISTINCT

    def collision(self) -> float:
        """Unbiased P(two distinct rows share this column's value)."""
        m = self.rows
        if m < 2:
            return 1.0
        k = self.counts.astype(np.float64)
        return float((k * (k - 1)).sum() / (m * (m - 1)))

    def match(self, other: ColumnCounts) -> float:
        """P(a row of this split and a row of `other` share this column's value)."""
        if self.rows == 0 or other.rows == 0:
            return 1.0
        _, ia, ib = np.intersect1d(self.values, other.values, assume_unique=True, return_indices=True)
        return float((self.counts[ia].astype(np.float64) * other.counts[ib]).sum() / (self.rows * other.rows))


class FingerprintStore(Detector):
    """Collects split/label codes and content fingerprints for every scanned sample.

    Memory is ~40 bytes/sample (+256 bytes when a MinHash signature is present); raw media is never kept.
    """

    group = "exact_dups"
    rules = ()

    def __init__(self, *, float_decimals: int = 6, keep_refs: bool = False, num_perm: int = 64) -> None:
        self.float_decimals = float_decimals
        self.keep_refs = keep_refs
        self.sample_ids: list[str] = []
        self.split_names: list[str] = []
        self.label_names: list[str] = []
        self._split_code: dict[str, int] = {}
        self._label_code: dict[str, int] = {}
        self.split = _Grow(np.int16)
        self.label = _Grow(np.int32)
        self.content = _Grow(np.uint64)      # exact-duplicate key (pixels / normalized text / feature row)
        self.valid = _Grow(np.bool_)         # sample has a usable content key
        self.short = _Grow(np.bool_)         # short text (template answers, "yes", "ok", ...)
        self.phash = _Grow(np.uint64)
        self.dhash = _Grow(np.uint64)
        self.has_phash = _Grow(np.bool_)
        self.minhash = _Grow(np.uint32, num_perm)
        self.has_minhash = _Grow(np.bool_)
        self.modality: Modality | None = None
        self.refs: dict[int, PayloadRef] = {}
        self.texts: dict[int, str] = {}  # only for evidence snippets of the first samples per key (bounded)
        self.short_chars = 20
        self.short_tokens = 4
        self.row_feature_cols: tuple[str, ...] | None = None
        self.col_counts: dict[int, dict[str, ColumnCounts]] = {}  # split code -> feature column -> value counts

    # ---------------------------------------------------------------------------------------
    def code_split(self, split: str) -> int:
        if split not in self._split_code:
            self._split_code[split] = len(self.split_names)
            self.split_names.append(split)
        return self._split_code[split]

    def code_label(self, label: Any) -> int:
        if label is None or (isinstance(label, float) and label != label):
            return NO_LABEL
        key = str(label)
        if key not in self._label_code:
            self._label_code[key] = len(self.label_names)
            self.label_names.append(key)
        return self._label_code[key]

    def observe(self, chunk: SampleChunk) -> None:
        n = len(chunk)
        if n == 0:
            return
        if self.modality is None:
            self.modality = chunk.modality
        start = len(self.sample_ids)
        self.sample_ids.extend(chunk.sample_ids)
        self.split.extend(np.full(n, self.code_split(chunk.split), dtype=np.int16))
        labels = chunk.labels or [None] * n
        self.label.extend(np.fromiter((self.code_label(v) for v in labels), dtype=np.int32, count=n))

        content = np.zeros(n, dtype=np.uint64)
        valid = np.zeros(n, dtype=bool)
        short = np.zeros(n, dtype=bool)
        ph = np.zeros(n, dtype=np.uint64)
        dh = np.zeros(n, dtype=np.uint64)
        has_ph = np.zeros(n, dtype=bool)
        mh = np.zeros((n, self.minhash.width), dtype=np.uint32)
        has_mh = np.zeros(n, dtype=bool)

        infos: list[ImageInfo] | None = chunk.features.get("image")
        prints: list[TextPrint | None] | None = chunk.features.get("text")
        if infos is not None:
            for i, info in enumerate(infos):
                if info.ok and info.pixel_hash is not None:
                    content[i] = info.pixel_hash
                    valid[i] = True
                if info.ok and info.phash is not None and info.dhash is not None:
                    ph[i], dh[i], has_ph[i] = info.phash, info.dhash, True
            if self.keep_refs and chunk.images is not None:
                for i, ref in enumerate(chunk.images):
                    if ref.kind == "file" and ref.opener is not None:
                        self.refs[start + i] = ref
        elif prints is not None:
            texts = chunk.texts or []
            for i, tp in enumerate(prints):
                if tp is None:
                    continue
                content[i] = tp.norm_hash
                valid[i] = True
                short[i] = tp.chars < self.short_chars or tp.tokens < self.short_tokens
                if tp.minhash is not None:
                    mh[i], has_mh[i] = tp.minhash, True
                if len(self.texts) < 20_000 and i < len(texts) and texts[i]:
                    self.texts[start + i] = texts[i][:160]  # type: ignore[index]
        elif chunk.table is not None and chunk.modality in (Modality.TABULAR, Modality.TIMESERIES):
            excluded = chunk.roles.non_feature()
            cols = [c for c in chunk.table.column_names if c not in excluded]
            if self.row_feature_cols is None:
                self.row_feature_cols = tuple(sorted(cols))
            if cols:
                per_col: dict[str, np.ndarray] = {}
                content, valid = row_hashes(chunk.table, cols, self.float_decimals, column_values=per_col)
                counts = self.col_counts.setdefault(self._split_code[chunk.split], {})
                for col, values in per_col.items():
                    counts.setdefault(col, ColumnCounts()).add(values[valid])

        self.content.extend(content)
        self.valid.extend(valid)
        self.short.extend(short)
        self.phash.extend(ph)
        self.dhash.extend(dh)
        self.has_phash.extend(has_ph)
        self.minhash.extend(mh)
        self.has_minhash.extend(has_mh)

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        return []

    # ---- helpers for detectors -------------------------------------------------------------
    def chance_pairs(self, a: int, b: int, n_a: int, n_b: int) -> float | None:
        """Expected identical-row pairs by chance (columns assumed independent) within split `a` (a == b) or
        between splits a and b; None when the splits hash different column sets (rows can never match)."""
        ca, cb = self.col_counts.get(a), self.col_counts.get(b)
        if not ca or not cb or set(ca) != set(cb):
            return None
        p = 1.0
        for col, counts in ca.items():
            p *= counts.collision() if a == b else counts.match(cb[col])
        pairs = n_a * (n_a - 1) / 2 if a == b else n_a * n_b
        return pairs * p

    @property
    def size(self) -> int:
        return len(self.sample_ids)

    def ordered_split_codes(self) -> list[int]:
        return [self._split_code[s] for s in order_splits(self.split_names)]

    def label_of(self, idx: int) -> str | None:
        code = int(self.label.view()[idx])
        return None if code == NO_LABEL else self.label_names[code]

    def split_of(self, idx: int) -> str:
        return self.split_names[int(self.split.view()[idx])]

    def thumbnail(self, idx: int, size: int = 96) -> str | None:
        ref = self.refs.get(idx)
        if ref is None:
            return None
        try:
            with Image.open(io.BytesIO(ref.read_bytes(limit=32 * 1024 * 1024))) as im:
                im.thumbnail((size, size))
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, "JPEG", quality=70)
        except Exception:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def snippet(self, idx: int) -> str | None:
        text = self.texts.get(idx)
        if text is None:
            return None
        return text if len(text) <= 120 else text[:117] + "..."
