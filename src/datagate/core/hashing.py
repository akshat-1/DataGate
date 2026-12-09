"""Deterministic content fingerprints: perceptual image hashes, MinHash text signatures, row hashes."""

from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import xxhash
from PIL import Image

from datagate.core.determinism import h64

U64 = np.uint64
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
NULL_SENTINEL = np.uint64(0x9E3779B97F4A7C15)
NAN_SENTINEL = np.uint64(0x7FF8DEADBEEF0001)


# ---- images ----------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    m[0, :] /= math.sqrt(2.0)
    return m


def _bits_to_int(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits.astype(np.uint8)).tobytes(), "big")


def _gray(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGBA").convert("RGB") if "A" in img.mode or img.mode == "P" else img.convert("RGB")
    return np.asarray(img.convert("L").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def phash(img: Image.Image) -> int:
    """64-bit DCT perceptual hash (robust to resizing and re-compression)."""
    d = _dct_matrix(32)
    coeffs = d @ _gray(img, (32, 32)) @ d.T
    block = coeffs[:8, :8].flatten()
    return _bits_to_int(block > np.median(block[1:]))


def dhash(img: Image.Image) -> int:
    """64-bit gradient hash, used as a confirming second signal."""
    x = _gray(img, (9, 8))
    return _bits_to_int(x[:, 1:] > x[:, :-1])


def popcount64(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=U64)
    return _POP8[a.view(np.uint8).reshape(-1, 8)].sum(axis=1).astype(np.int64)


def band_slices(threshold: int) -> list[tuple[int, int]]:
    """Split 64 bits into threshold+1 bands: any pair within `threshold` bits shares one band exactly."""
    n = max(1, threshold + 1)
    widths = [64 // n + (1 if i < 64 % n else 0) for i in range(n)]
    out, off = [], 0
    for w in widths:
        out.append((off, w))
        off += w
    return out


def band_keys(hashes: np.ndarray, offset: int, width: int) -> np.ndarray:
    mask = U64((1 << width) - 1) if width < 64 else U64(0xFFFFFFFFFFFFFFFF)
    return (hashes >> U64(offset)) & mask


# ---- text ------------------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return _WS.sub(" ", text).strip()


MAX_SHINGLE_CHARS = 20_000


def shingle_text(norm: str) -> list[str]:
    """Character 5-gram shingles of punctuation-free, whitespace-collapsed text (robust to word edits)."""
    plain = _WS.sub(" ", _PUNCT.sub(" ", norm)).strip()[:MAX_SHINGLE_CHARS]
    if len(plain) < 5:
        return [plain] if plain else []
    return list({plain[i:i + 5] for i in range(len(plain) - 4)})


_POW5 = np.array([1099511628211 ** (4 - j) % (1 << 64) for j in range(5)], dtype=U64)


def shingle_hashes(norm: str) -> np.ndarray:
    """Unique 64-bit hashes of byte 5-grams of the punctuation-free text (vectorized equivalent of
    hashing `shingle_text` output; robust to word edits)."""
    plain = _WS.sub(" ", _PUNCT.sub(" ", norm)).strip()[:MAX_SHINGLE_CHARS]
    b = np.frombuffer(plain.encode("utf-8", "surrogatepass"), dtype=np.uint8).astype(U64)
    if len(b) == 0:
        return np.empty(0, dtype=U64)
    if len(b) < 5:
        return np.array([xxhash.xxh64_intdigest(plain.encode("utf-8", "surrogatepass"))], dtype=U64)
    with np.errstate(over="ignore"):
        h = np.zeros(len(b) - 4, dtype=U64)
        for j in range(5):
            h += b[j: len(b) - 4 + j] * _POW5[j]
    return np.unique(_splitmix(h))


class MinHasher:
    """One-permutation MinHash with rotation densification (Shrivastava & Li, 2014).

    Each shingle is hashed once and routed to one of `num_perm` bins; a bin keeps its minimum value, and
    empty bins borrow from the next non-empty bin. Equal slots estimate Jaccard similarity like classic
    MinHash, at O(shingles) instead of O(shingles x num_perm) cost. Deterministic for a given seed.
    """

    _SENTINEL = U64(1 << 32)
    _ROT = U64(0x9E3779B1)

    def __init__(self, num_perm: int = 64, seed: int = 0) -> None:
        if num_perm & (num_perm - 1):
            raise ValueError("num_perm must be a power of two")
        self.num_perm = num_perm
        self.bits = num_perm.bit_length() - 1
        self.salt = U64(xxhash.xxh64_intdigest(f"datagate-minhash-{seed}".encode()))

    def _sketch(self, hv: np.ndarray, doc: np.ndarray, n_docs: int) -> np.ndarray:
        mixed = _splitmix(hv ^ self.salt)
        shift = U64(64 - self.bits)
        bins = (mixed >> shift).astype(np.int64)
        vals = (mixed >> U64(64 - self.bits - 32)) & U64(0xFFFFFFFF)
        flat = np.full(n_docs * self.num_perm, self._SENTINEL, dtype=U64)
        np.minimum.at(flat, doc * self.num_perm + bins, vals)
        sig = flat.reshape(n_docs, self.num_perm)
        empty = sig == self._SENTINEL
        if empty.any():
            src = sig.copy()
            pending = empty.copy()
            with np.errstate(over="ignore"):
                for t in range(1, self.num_perm):
                    rolled = np.roll(src, -t, axis=1)
                    take = pending & (rolled != self._SENTINEL)
                    if take.any():
                        sig[take] = (rolled[take] + U64(t) * self._ROT) & U64(0xFFFFFFFF)
                        pending &= ~take
                    if not pending.any():
                        break
            sig[pending] = U64(0xFFFFFFFF)  # documents without any shingle
        return sig.astype(np.uint32)

    def signature(self, shingles: list[str] | np.ndarray) -> np.ndarray:
        if len(shingles) == 0:
            return np.full(self.num_perm, 0xFFFFFFFF, dtype=np.uint32)
        if isinstance(shingles, np.ndarray):
            hv = shingles.astype(U64, copy=False)
        else:
            hv = np.fromiter((xxhash.xxh64_intdigest(s.encode("utf-8", "surrogatepass")) for s in shingles),
                             dtype=U64, count=len(shingles))
        return self._sketch(hv, np.zeros(len(hv), dtype=np.int64), 1)[0]

    def signatures(self, texts: list[str]) -> np.ndarray:
        """Batched sketch of many normalized texts (same result as `signature(shingle_hashes(t))`)."""
        n = len(texts)
        if n == 0:
            return np.empty((0, self.num_perm), dtype=np.uint32)
        plains = [_WS.sub(" ", _PUNCT.sub(" ", t)).strip()[:MAX_SHINGLE_CHARS].encode("utf-8", "surrogatepass")
                  for t in texts]
        lengths = np.fromiter((len(p) for p in plains), dtype=np.int64, count=n)
        counts = np.maximum(lengths - 4, 0)
        buf = np.frombuffer(b"".join(plains), dtype=np.uint8).astype(U64)
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        total = len(buf)
        parts_h: list[np.ndarray] = []
        parts_d: list[np.ndarray] = []
        if counts.sum():
            with np.errstate(over="ignore"):
                h = np.zeros(max(total - 4, 0), dtype=U64)
                for j in range(5):
                    h += buf[j: total - 4 + j] * _POW5[j]
            docs = np.nonzero(counts)[0]
            pos = _ranges(starts[docs], counts[docs])  # windows that stay inside their own document
            parts_h.append(_splitmix(h[pos]))
            parts_d.append(np.repeat(docs, counts[docs]))
        short = np.nonzero((lengths > 0) & (lengths < 5))[0]
        if len(short):
            parts_h.append(np.array([xxhash.xxh64_intdigest(plains[i]) for i in short.tolist()], dtype=U64))
            parts_d.append(short.astype(np.int64))
        if not parts_h:
            return np.full((n, self.num_perm), 0xFFFFFFFF, dtype=np.uint32)
        return self._sketch(np.concatenate(parts_h), np.concatenate(parts_d), n)


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + c) for every (s, c), vectorized."""
    total = int(counts.sum())
    offsets = np.repeat(starts - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    return np.arange(total) + offsets


# ---- tabular rows ----------------------------------------------------------------------------
def _splitmix(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = z + U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
        return z ^ (z >> U64(31))


def column_hash(arr: pa.ChunkedArray | pa.Array, decimals: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Normalized per-value uint64 hashes and a non-null mask, or None for unsupported types."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    t = arr.type
    if pa.types.is_dictionary(t):
        arr = arr.cast(t.value_type)
        t = arr.type
    valid = ~np.asarray(arr.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    if pa.types.is_floating(t) or pa.types.is_decimal(t):
        x = np.asarray(pc.cast(arr, pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            x = np.round(x, decimals) + 0.0  # +0.0 folds -0.0 into 0.0
        out = x.view(U64).copy()
        out[np.isnan(x)] = NAN_SENTINEL
    elif pa.types.is_integer(t) or pa.types.is_boolean(t):
        out = np.asarray(pc.cast(arr, pa.int64()).fill_null(0).to_numpy(zero_copy_only=False)).view(U64).copy()
    elif pa.types.is_temporal(t):
        out = np.asarray(pc.cast(pc.cast(arr, pa.timestamp("us")) if pa.types.is_date(t) else arr, pa.int64())
                         .fill_null(0).to_numpy(zero_copy_only=False)).view(U64).copy()
    elif pa.types.is_string(t) or pa.types.is_large_string(t):
        norm = pc.utf8_lower(pc.utf8_trim_whitespace(arr)).to_pylist()
        out = np.fromiter((h64(s) if s is not None else 0 for s in norm), dtype=U64, count=len(norm))
    else:
        return None
    out[~valid] = NULL_SENTINEL
    return out, valid


def row_hashes(table: pa.Table, columns: list[str], decimals: int, *,
               column_values: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Order-independent hash of the given columns per row; also returns rows having any non-null value.
    When `column_values` is given it receives each hashed column's normalized per-value hashes."""
    n = table.num_rows
    acc = np.zeros(n, dtype=U64)
    any_valid = np.zeros(n, dtype=bool)
    names = table.column_names
    for col in sorted(set(columns)):
        res = column_hash(table.column(names.index(col)), decimals)
        if res is None:
            continue
        values, valid = res
        if column_values is not None:
            column_values[col] = values
        acc = acc + _splitmix(values ^ U64(h64(col)))  # sum of per-column mixes: column-order independent
        any_valid |= valid
    return _splitmix(acc), any_valid
