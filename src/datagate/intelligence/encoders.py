"""Embedding encoders for the opt-in semantic analyses.

- `FastEmbedEncoder`: ONNX models on CPU via `fastembed` (extra `datagate[semantic]`). The first use downloads
  model weights, which is the only network access the semantic layer ever makes.
- `PrecomputedEncoder`: your own embeddings keyed by DataGate sample id (.parquet or .npz).
- `HashingEncoder`: model-free lexical/colour baseline. No download, deterministic; much weaker than a real
  model (it cannot see paraphrases with new words or object identity). Used by tests and air-gapped smoke runs.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from datagate.core.errors import UsageError
from datagate.core.hashing import normalize_text

SEMANTIC_HINT = "install the extra: pip install 'datagate[semantic]' (fastembed + scikit-learn, CPU only)"


class Encoder(Protocol):
    name: str
    text_threshold: float | None  # default cosine for semantic duplicates, None -> config threshold
    image_threshold: float | None

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...

    def encode_images(self, images: list[Image.Image]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 0)


def require(module: str, what: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise UsageError(f"{what} needs the '{module}' package, which is not installed", hint=SEMANTIC_HINT)


def default_model_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "datagate" / "models"


# ---- hashing baseline --------------------------------------------------------------------------
_STOP = ["a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "of", "on", "or", "our", "she", "that", "the", "their", "them", "they", "this", "to", "was", "we", "were", "which", "will", "with", "you", "your"]


class HashingEncoder:
    """Bag of words + in-word character 4-grams hashed into `dim` signed buckets (text, via scikit-learn's
    HashingVectorizer); joint 8x8x8 RGB histogram (images)."""

    name = "hashing"
    # calibrated on the bundled fixtures: rewordings 0.73-0.84 vs unrelated <= 0.31; crops >= 0.96 vs <= 0.80
    text_threshold: float | None = 0.65
    image_threshold: float | None = 0.95

    def __init__(self, dim: int = 512, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        self._vecs: Any = None

    def _vectorizers(self) -> Any:
        if self._vecs is None:
            from sklearn.feature_extraction.text import HashingVectorizer

            common = dict(n_features=self.dim, alternate_sign=True, norm=None, lowercase=False,
                          preprocessor=normalize_text, dtype=np.float32)
            self._vecs = (HashingVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", stop_words=_STOP,
                                            **common),
                          HashingVectorizer(analyzer="char_wb", ngram_range=(4, 4), **common))
        return self._vecs

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        words, chars = self._vectorizers()
        v = (words.transform(texts) + chars.transform(texts)).toarray()
        return l2_normalize(np.sign(v) * np.sqrt(np.abs(v)))

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        out = np.zeros((len(images), 512), dtype=np.float32)
        for i, im in enumerate(images):
            a = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.uint8) >> 5
            idx = (a[..., 0].astype(np.int32) << 6) | (a[..., 1].astype(np.int32) << 3) | a[..., 2]
            out[i] = np.sqrt(np.bincount(idx.ravel(), minlength=512).astype(np.float32))
        return l2_normalize(out)


# ---- fastembed --------------------------------------------------------------------------------
class FastEmbedEncoder:
    name = "fastembed"
    text_threshold: float | None = None
    image_threshold: float | None = None

    def __init__(self, text_model: str, image_model: str, cache_dir: str | None = None,
                 threads: int | None = None) -> None:
        require("fastembed", "the fastembed encoder")
        self.text_model, self.image_model = text_model, image_model
        self.cache_dir = str(Path(cache_dir).expanduser()) if cache_dir else str(default_model_cache())
        self.threads = threads
        self._text: Any = None
        self._image: Any = None

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if self._text is None:
            from fastembed import TextEmbedding

            self._text = TextEmbedding(model_name=self.text_model, cache_dir=self.cache_dir, threads=self.threads)
        return l2_normalize(np.stack(list(self._text.embed(texts, batch_size=64))))

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, 1), dtype=np.float32)
        if self._image is None:
            from fastembed import ImageEmbedding

            self._image = ImageEmbedding(model_name=self.image_model, cache_dir=self.cache_dir, threads=self.threads)
        return l2_normalize(np.stack(list(self._image.embed([im.convert("RGB") for im in images], batch_size=32))))


# ---- precomputed ------------------------------------------------------------------------------
class PrecomputedEncoder:
    """Embeddings supplied by the user, looked up by DataGate sample id (as shown in reports)."""

    name = "precomputed"
    text_threshold: float | None = None
    image_threshold: float | None = None

    def __init__(self, path: str) -> None:
        p = Path(path).expanduser()
        if not p.is_file():
            raise UsageError(f"embeddings file not found: {path}")
        ids, mat = _load_embeddings(p)
        if len(ids) != len(mat):
            raise UsageError(f"{path}: {len(ids)} ids but {len(mat)} embedding rows")
        if len(set(ids)) != len(ids):
            raise UsageError(f"{path}: sample ids are not unique")
        self.index = {sid: i for i, sid in enumerate(ids)}
        self.matrix = l2_normalize(mat)

    def lookup(self, sample_id: str) -> np.ndarray | None:
        i = self.index.get(sample_id)
        return None if i is None else self.matrix[i]

    def encode_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - never called
        raise NotImplementedError("precomputed embeddings are looked up by sample id")

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:  # pragma: no cover - never called
        raise NotImplementedError("precomputed embeddings are looked up by sample id")


def _load_embeddings(p: Path) -> tuple[list[str], np.ndarray]:
    suffix = p.suffix.lower()
    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            if "ids" not in z or "embeddings" not in z:
                raise UsageError(f"{p}: .npz must contain arrays 'ids' and 'embeddings'")
            return [str(s) for s in z["ids"]], np.asarray(z["embeddings"], dtype=np.float32)
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        t = pq.read_table(p)
        cols = set(t.column_names)
        emb_col = next((c for c in ("embedding", "embeddings", "vector") if c in cols), None)
        if "sample_id" not in cols or emb_col is None:
            raise UsageError(f"{p}: parquet needs a 'sample_id' column and an 'embedding' list column")
        ids = [str(s) for s in t.column("sample_id").to_pylist()]
        vecs = t.column(emb_col).to_pylist()
        if not vecs or any(v is None for v in vecs) or len({len(v) for v in vecs}) != 1:
            raise UsageError(f"{p}: embeddings must be non-null lists of equal length")
        return ids, np.asarray(vecs, dtype=np.float32)
    raise UsageError(f"unsupported embeddings file {p.name}: use .parquet (sample_id, embedding) or .npz (ids, "
                     "embeddings)")


def make_encoder(semantic: Any, seed: int = 0, threads: int | None = None) -> Encoder | PrecomputedEncoder:
    if semantic.embeddings:
        return PrecomputedEncoder(semantic.embeddings)
    if semantic.encoder == "hashing":
        return HashingEncoder(seed=seed)
    return FastEmbedEncoder(semantic.text_model, semantic.image_model, semantic.model_cache_dir, threads)
