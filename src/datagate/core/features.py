"""Decode each payload exactly once and attach derived features for every detector to share."""

from __future__ import annotations

import io
import os
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from datagate.core.determinism import h64
from datagate.core.errors import BudgetExhausted, MemberTooLarge
from datagate.core.hashing import MinHasher, dhash, normalize_text, phash
from datagate.core.records import EventSink, PayloadRef, SampleChunk

Image.MAX_IMAGE_PIXELS = None  # we enforce our own (configurable) pixel limit before decoding


@dataclass(frozen=True)
class ImageInfo:
    ok: bool
    error: str | None = None
    zero_byte: bool = False
    bomb: bool = False
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    format: str | None = None
    nbytes: int = 0
    content_hash: int | None = None
    pixel_hash: int | None = None  # hash of decoded pixels + size + mode (catches lossless re-encodes)
    phash: int | None = None
    dhash: int | None = None
    pixels: Image.Image | None = field(default=None, compare=False, repr=False)  # RGB copy for encoders


@dataclass(frozen=True)
class TextPrint:
    norm_hash: int
    chars: int
    tokens: int
    minhash: np.ndarray | None = None


PIXELS_SIDE = 256


def analyze_image(ref: PayloadRef, max_bytes: int | None, max_pixels: int, hashes: bool = False,
                  keep_pixels: bool = False) -> ImageInfo:
    try:
        data = ref.read_bytes(limit=max_bytes)
    except (BudgetExhausted, KeyboardInterrupt):
        raise
    except (OSError, ValueError, MemberTooLarge) as exc:
        return ImageInfo(ok=False, error=f"unreadable: {exc}"[:200])
    if not data:
        return ImageInfo(ok=False, zero_byte=True, error="empty payload")
    ch = h64(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(data)) as im:
                fmt = im.format
                w, h = im.size
                mode = im.mode
                if w * h > max_pixels:
                    return ImageInfo(ok=False, bomb=True, width=w, height=h, mode=mode, format=fmt,
                                     nbytes=len(data), content_hash=ch,
                                     error=f"{w}x{h} exceeds the {max_pixels}-pixel limit")
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                px = ph = dh = None
                if hashes:
                    px = h64(f"{w}x{h}:{mode}".encode() + im.tobytes())
                    ph, dh = phash(im), dhash(im)
                pixels = None
                if keep_pixels:
                    pixels = im.convert("RGB")
                    pixels.thumbnail((PIXELS_SIDE, PIXELS_SIDE))
    except Exception as exc:
        return ImageInfo(ok=False, error=f"{type(exc).__name__}: {exc}"[:200], nbytes=len(data), content_hash=ch)
    return ImageInfo(ok=True, width=w, height=h, mode=mode, format=fmt, nbytes=len(data), content_hash=ch,
                     pixel_hash=px, phash=ph, dhash=dh, pixels=pixels)


def text_prints(texts: list[str | None], minhasher: MinHasher | None, min_chars: int) -> list[TextPrint | None]:
    norms = [normalize_text(t) if t and t.strip() else None for t in texts]
    want = [i for i, n in enumerate(norms) if n is not None and minhasher is not None and len(n) >= min_chars]
    sigs = minhasher.signatures([norms[i] for i in want]) if minhasher is not None and want else None  # type: ignore[misc]
    sig_of = {i: sigs[k] for k, i in enumerate(want)} if sigs is not None else {}
    return [None if n is None else TextPrint(norm_hash=h64(n), chars=len(n), tokens=len(n.split()),
                                             minhash=sig_of.get(i)) for i, n in enumerate(norms)]


class FeatureExtractor:
    def __init__(self, events: EventSink, *, workers: int | None = None, max_bytes: int | None = None,
                 max_pixels: int = 178_956_970, fingerprints: bool = False, minhash: bool = False,
                 text_min_chars: int = 40, seed: int = 0,
                 keep_pixels: Callable[[str, str], bool] | None = None) -> None:
        self.events = events
        self.fingerprints = fingerprints
        self.minhasher = MinHasher(seed=seed) if minhash else None
        self.text_min_chars = text_min_chars
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels
        self.keep_pixels = keep_pixels  # (split, sample_id) -> keep a decoded RGB copy (semantic encoders)
        self.workers = workers or min(8, os.cpu_count() or 2)
        self._pool: ThreadPoolExecutor | None = None

    def enrich(self, chunk: SampleChunk) -> None:
        if chunk.images is not None and "image" not in chunk.features:
            refs = chunk.images
            keep = [self.keep_pixels(chunk.split, sid) if self.keep_pixels else False for sid in chunk.sample_ids]

            def run(i: int) -> ImageInfo:
                return analyze_image(refs[i], self.max_bytes, self.max_pixels, self.fingerprints, keep[i])

            if self.workers > 1 and len(refs) > 4:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="datagate-img")
                infos = list(self._pool.map(run, range(len(refs))))
            else:
                infos = [run(i) for i in range(len(refs))]
            chunk.features["image"] = infos
            for sid, info in zip(chunk.sample_ids, infos, strict=True):
                if info.zero_byte:
                    self.events.emit("ZERO_BYTE_FILE", sid, "image payload is empty", chunk.split, sid)
        if chunk.texts is not None and self.fingerprints and "text" not in chunk.features:
            chunk.features["text"] = text_prints(chunk.texts, self.minhasher, self.text_min_chars)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
