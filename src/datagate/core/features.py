"""Decode each payload exactly once and attach derived features for every detector to share."""

from __future__ import annotations

import io
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from PIL import Image

from datagate.core.determinism import h64
from datagate.core.errors import BudgetExhausted, MemberTooLarge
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


def analyze_image(ref: PayloadRef, max_bytes: int | None, max_pixels: int) -> ImageInfo:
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
    except Exception as exc:
        return ImageInfo(ok=False, error=f"{type(exc).__name__}: {exc}"[:200], nbytes=len(data), content_hash=ch)
    return ImageInfo(ok=True, width=w, height=h, mode=mode, format=fmt, nbytes=len(data), content_hash=ch)


class FeatureExtractor:
    def __init__(self, events: EventSink, *, workers: int | None = None, max_bytes: int | None = None,
                 max_pixels: int = 178_956_970) -> None:
        self.events = events
        self.max_bytes = max_bytes
        self.max_pixels = max_pixels
        self.workers = workers or min(8, os.cpu_count() or 2)
        self._pool: ThreadPoolExecutor | None = None

    def enrich(self, chunk: SampleChunk) -> None:
        if chunk.images is not None and "image" not in chunk.features:
            refs = chunk.images
            if self.workers > 1 and len(refs) > 4:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="datagate-img")
                infos = list(self._pool.map(lambda r: analyze_image(r, self.max_bytes, self.max_pixels), refs))
            else:
                infos = [analyze_image(r, self.max_bytes, self.max_pixels) for r in refs]
            chunk.features["image"] = infos
            for sid, info in zip(chunk.sample_ids, infos, strict=True):
                if info.zero_byte:
                    self.events.emit("ZERO_BYTE_FILE", sid, "image payload is empty", chunk.split, sid)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
