"""Seekable file object over HTTP Range requests, with a small segment cache.

Lets pyarrow (Parquet footers / row groups) and zipfile (central directory) read remote files
by transferring only the byte ranges they actually touch.
"""

from __future__ import annotations

import io
import threading
from collections import OrderedDict

from datagate.connectors.remote.http_client import HttpClient


class RemoteFile(io.RawIOBase):
    def __init__(self, client: HttpClient, url: str, size: int, *, min_fetch: int = 64 * 1024,
                 cache_bytes: int = 32 * 1024 * 1024, name: str | None = None) -> None:
        self._client = client
        self.url = url
        self.size = size
        self.min_fetch = min_fetch
        self.cache_bytes = cache_bytes
        self.name = name or url
        self._pos = 0
        self._segments: OrderedDict[int, bytes] = OrderedDict()
        self._cached = 0
        self._lock = threading.RLock()  # the segment cache is shared by reader threads

    # io protocol ----------------------------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = pos
        return pos

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        with self._lock:
            return self._readinto(b)

    def _readinto(self, b: bytearray | memoryview) -> int:
        n = min(len(b), max(0, self.size - self._pos))
        if n == 0:
            return 0
        out = memoryview(b)
        filled = 0
        while filled < n:
            pos = self._pos + filled
            seg_start, seg = self._find(pos)
            if seg is None:
                seg_start, seg = self._fetch(pos, n - filled)
            off = pos - seg_start
            take = min(len(seg) - off, n - filled)
            out[filled:filled + take] = seg[off:off + take]
            filled += take
        self._pos += filled
        return filled

    # cache ----------------------------------------------------------------------------------
    def _find(self, pos: int) -> tuple[int, bytes | None]:
        for start, seg in self._segments.items():
            if start <= pos < start + len(seg):
                self._segments.move_to_end(start)
                return start, seg
        return pos, None

    def _fetch(self, pos: int, wanted: int) -> tuple[int, bytes]:
        length = min(max(wanted, self.min_fetch), self.size - pos)
        # stop before the next cached segment when that still satisfies the read
        nxt = min((s for s in self._segments if s > pos), default=None)
        if nxt is not None and nxt - pos >= wanted:
            length = min(length, nxt - pos)
        data = self._client.fetch_range(self.url, pos, pos + length - 1)
        self._segments[pos] = data
        self._cached += len(data)
        while self._cached > self.cache_bytes and len(self._segments) > 1:
            _, old = self._segments.popitem(last=False)
            self._cached -= len(old)
        return pos, data

    # planned reads ----------------------------------------------------------------------------
    def prefetch(self, spans: list[tuple[int, int]], *, max_gap: int = 64 * 1024,
                 max_request: int = 8 * 1024 * 1024) -> int:
        """Fetch byte spans [start, end) in few requests: sort, merge gaps < max_gap, cap each request.

        Returns the number of requests made. Segments land in the cache, so later reads cost nothing.
        """
        with self._lock:
            return self._prefetch(spans, max_gap, max_request)

    def _prefetch(self, spans: list[tuple[int, int]], max_gap: int, max_request: int) -> int:
        spans = sorted((max(0, s), min(self.size, e)) for s, e in spans if e > s)
        merged: list[list[int]] = []
        for s, e in spans:
            if merged and s - merged[-1][1] <= max_gap and e - merged[-1][0] <= max_request:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        requests = 0
        for s, e in merged:
            covered_start, seg = self._find(s)
            if seg is not None and covered_start + len(seg) >= e:
                continue
            data = self._client.fetch_range(self.url, s, e - 1)
            requests += 1
            self._segments[s] = data
            self._cached += len(data)
        while self._cached > self.cache_bytes and len(self._segments) > 1:
            _, old = self._segments.popitem(last=False)
            self._cached -= len(old)
        return requests
