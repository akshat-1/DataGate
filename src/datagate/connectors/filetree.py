"""FileTree: one abstraction over local folders, ZIP archives (local or remote) and remote file lists.

Layout inference and format readers are written once against this interface.
"""

from __future__ import annotations

import io
import os
import shutil
import stat
import tarfile
import threading
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, cast

from datagate.connectors.remote.budget import Budget, MeteredReader, Staging
from datagate.core.errors import BudgetExhausted, RangeUnsupportedAndTooLarge
from datagate.core.models import AccessMode


@dataclass(frozen=True)
class Entry:
    path: str  # posix, relative to the tree root
    size: int | None
    status: str = "ok"  # ok | broken | unreadable
    error: str | None = None
    version: str | None = None  # change token beyond size: mtime / ETag / CRC / content id (fingerprint cache)


@dataclass
class TreeInfo:
    provider: str
    display: str
    is_remote: bool
    access_modes: dict[str, AccessMode] = field(default_factory=dict)
    total_bytes: int | None = None
    range_supported: bool | None = None
    # change tokens for whole-source objects that are not tree entries (a single remote archive's ETag, ...)
    versions: dict[str, str] = field(default_factory=dict)


class FileTree(ABC):
    info: TreeInfo

    @abstractmethod
    def walk(self) -> list[Entry]: ...

    @abstractmethod
    def open(self, path: str) -> IO[bytes]:
        """Sequential binary stream (may raise BudgetExhausted / MemberTooLarge while reading)."""

    def open_seekable(self, path: str) -> IO[bytes] | str:
        """Seekable handle or local filesystem path (needed by Parquet / Arrow / ZIP readers)."""
        return self.open(path)

    def local_path(self, path: str) -> str | None:
        return None

    def can_reopen(self, path: str) -> bool:
        return True

    def close(self) -> None:
        return None


class LocalTree(FileTree):
    def __init__(self, root: Path) -> None:
        self.root = root
        self.info = TreeInfo(provider="local", display=str(root), is_remote=False)
        self._entries: list[Entry] | None = None

    def walk(self) -> list[Entry]:
        if self._entries is not None:
            return self._entries
        entries: list[Entry] = []
        if self.root.is_file():
            st = self.root.stat()
            entries.append(Entry(self.root.name, st.st_size, version=f"mtime={st.st_mtime_ns}"))
        else:
            visited: set[tuple[int, int]] = set()
            self._scan(self.root, "", entries, visited)
        entries.sort(key=lambda e: e.path)
        self._entries = entries
        self.info.total_bytes = sum(e.size or 0 for e in entries)
        return entries

    def _scan(self, directory: Path, prefix: str, out: list[Entry], visited: set[tuple[int, int]]) -> None:
        try:
            st = directory.stat()
        except OSError as exc:
            out.append(Entry(prefix.rstrip("/") or ".", None, "unreadable", str(exc)))
            return
        key = (st.st_dev, st.st_ino)
        if key in visited:
            out.append(Entry(prefix.rstrip("/"), None, "unreadable", "symlink loop"))
            return
        visited.add(key)
        try:
            items = sorted(os.scandir(directory), key=lambda d: d.name)
        except OSError as exc:
            out.append(Entry(prefix.rstrip("/") or ".", None, "unreadable", f"cannot list directory: {exc}"))
            return
        for item in items:
            rel = f"{prefix}{item.name}"
            if item.name.startswith(".") and item.name not in (".datagate.yaml",):
                continue
            try:
                if item.is_symlink():
                    try:
                        target_stat = os.stat(item.path)
                    except OSError as exc:
                        out.append(Entry(rel, None, "broken", f"broken symlink: {exc.strerror or exc}"))
                        continue
                    if stat.S_ISDIR(target_stat.st_mode):
                        self._scan(Path(item.path), rel + "/", out, visited)
                    else:
                        out.append(Entry(rel, target_stat.st_size, version=f"mtime={target_stat.st_mtime_ns}"))
                elif item.is_dir(follow_symlinks=False):
                    self._scan(Path(item.path), rel + "/", out, visited)
                elif item.is_file(follow_symlinks=False):
                    fst = item.stat(follow_symlinks=False)
                    if not os.access(item.path, os.R_OK):
                        out.append(Entry(rel, fst.st_size, "unreadable", "permission denied"))
                    else:
                        out.append(Entry(rel, fst.st_size, version=f"mtime={fst.st_mtime_ns}"))
            except OSError as exc:
                out.append(Entry(rel, None, "unreadable", str(exc)))

    def _resolve(self, path: str) -> Path:
        return self.root if self.root.is_file() else self.root / path

    def open(self, path: str) -> IO[bytes]:
        return open(self._resolve(path), "rb")

    def open_seekable(self, path: str) -> IO[bytes] | str:
        return str(self._resolve(path))

    def local_path(self, path: str) -> str | None:
        return str(self._resolve(path))


class ZipTree(FileTree):
    """ZIP archive over any seekable file object (local file, staged file, or RemoteFile)."""

    def __init__(self, fileobj: IO[bytes], budget: Budget, info: TreeInfo) -> None:
        self.budget = budget
        self.info = info
        try:
            self._zf = zipfile.ZipFile(fileobj)
        except zipfile.BadZipFile as exc:
            raise RangeUnsupportedAndTooLarge(f"not a readable ZIP archive: {info.display} ({exc})") from exc
        self._infos = {i.filename: i for i in self._zf.infolist() if not i.is_dir()}
        self._fileobj = fileobj

    def close(self) -> None:
        self._zf.close()
        self._fileobj.close()

    def walk(self) -> list[Entry]:
        out = []
        for name, zi in sorted(self._infos.items()):
            if _unsafe_member(name):
                out.append(Entry(name, zi.file_size, "unreadable", "unsafe member path"))
            else:
                out.append(Entry(name, zi.file_size, version=f"crc={zi.CRC:08x}"))
        return out

    def open(self, path: str) -> IO[bytes]:
        zi = self._infos[path]
        self.budget.check_member(path, zi.file_size, zi.compress_size)
        raw = self._zf.open(zi)
        return io.BufferedReader(MeteredReader(raw, path, self.budget.max_member_bytes))

    def open_seekable(self, path: str) -> IO[bytes] | str:
        with self.open(path) as fh:
            return io.BytesIO(fh.read())

    def prefetch(self, paths: list[str]) -> None:
        """Warm a RemoteFile cache with the members about to be read (coalesced Range requests)."""
        fetch = getattr(self._fileobj, "prefetch", None)
        if fetch is None:
            return
        spans = []
        for p in paths:
            zi = self._infos.get(p)
            if zi is not None:
                start = zi.header_offset
                spans.append((start, start + 30 + len(zi.orig_filename.encode()) + len(zi.extra) + 1024
                              + zi.compress_size))
        _prefetch_in_groups(fetch, spans, getattr(self._fileobj, "cache_bytes", 32 << 20))


TAR_INDEX_MAX_MEMBERS = 50_000


class TarIndexTree(FileTree):
    """Uncompressed TAR over a seekable file object: index the headers (seeking past member data), then read
    only the members a bounded scan picks. Over HTTP the index costs one small Range read per member."""

    def __init__(self, fileobj: IO[bytes], budget: Budget, info: TreeInfo, *,
                 max_members: int = TAR_INDEX_MAX_MEMBERS) -> None:
        self.budget = budget
        self.info = info
        self._fileobj = fileobj
        saved = getattr(fileobj, "min_fetch", None)
        if saved is not None:
            fileobj.min_fetch = 1024  # type: ignore[attr-defined]  # header + tarfile's 1-byte EOF probe before it
        try:
            self._tf = tarfile.open(fileobj=fileobj, mode="r:")  # noqa: SIM115 - closed in close()
            self._members: dict[str, tarfile.TarInfo] = {}
            for m in self._tf:
                if len(self._members) >= max_members:
                    raise TarIndexTooLarge(f"more than {max_members} members")
                if m.isfile():
                    self._members[m.name] = m
        except tarfile.TarError as exc:
            raise TarIndexTooLarge(f"not an indexable tar: {exc}") from exc
        finally:
            if saved is not None:
                fileobj.min_fetch = saved  # type: ignore[attr-defined]
        self._tf.members = []  # type: ignore[attr-defined]  # the index lives in self._members
        # tarfile member readers seek+read the shared file object without locking (unlike zipfile), and
        # payloads are decoded on a thread pool: read each member whole under one lock per archive.
        self._lock = threading.Lock()

    def close(self) -> None:
        self._tf.close()
        self._fileobj.close()

    def walk(self) -> list[Entry]:
        out = []
        for name, m in sorted(self._members.items()):
            if _unsafe_member(name):
                out.append(Entry(name, m.size, "unreadable", "unsafe member path"))
            else:
                out.append(Entry(name, m.size, version=f"mtime={int(m.mtime)}"))
        return out

    def open(self, path: str) -> IO[bytes]:
        m = self._members[path]
        self.budget.check_member(path, m.size)
        with self._lock:
            raw = self._tf.extractfile(m)
            if raw is None:
                raise OSError(f"cannot read tar member {path}")
            with raw:
                data = raw.read(self.budget.max_member_bytes + 1 if self.budget.max_member_bytes else -1)
        return io.BufferedReader(MeteredReader(io.BytesIO(data), path, self.budget.max_member_bytes))

    def open_seekable(self, path: str) -> IO[bytes] | str:
        with self.open(path) as fh:
            return io.BytesIO(fh.read())

    def prefetch(self, paths: list[str]) -> None:
        fetch = getattr(self._fileobj, "prefetch", None)
        if fetch is None:
            return
        spans = [(m.offset_data, m.offset_data + m.size) for m in (self._members.get(p) for p in paths) if m]
        _prefetch_in_groups(fetch, spans, getattr(self._fileobj, "cache_bytes", 32 << 20))


class TarIndexTooLarge(Exception):
    """The tar cannot (or should not) be indexed; callers fall back to a sequential stream."""


def _prefetch_in_groups(fetch: Callable[..., int], spans: list[tuple[int, int]],
                        cache_bytes: int) -> None:
    """Prefetch in groups that fit half the cache, so earlier members are not evicted before they are read.

    Gaps are bridged only up to the typical member size (at most 64 KiB): merging trades a few unwanted bytes
    for fewer requests, but with small members a 64 KiB bridge would pull in most of the archive."""
    if not spans:
        return
    avg = sum(e - s for s, e in spans) // len(spans)
    gap = min(64 * 1024, max(4096, avg))
    budget = max(1, cache_bytes // 2)
    group: list[tuple[int, int]] = []
    used = 0
    for s, e in spans:
        if group and used + (e - s) > budget:
            fetch(group, max_gap=gap)
            group, used = [], 0
        group.append((s, e))
        used += e - s
    if group:
        fetch(group, max_gap=gap)


@dataclass
class RemoteEntry:
    path: str
    url: str
    size: int | None
    version: str | None = None  # ETag / content id from the listing, when the provider gives one


class RemoteTree(FileTree):
    """Flat list of remote files (HTTP / HF / Kaggle / Drive) opened via Range reads or streams."""

    def __init__(self, client: Any, entries: list[RemoteEntry], staging: Staging, info: TreeInfo,
                 resolver: Callable[[RemoteEntry], None] | None = None) -> None:
        self.client = client
        self.staging = staging
        self.info = info
        self._entries = {e.path: e for e in entries}
        self._resolver = resolver  # lazily turns a listing URL into a direct download URL (Drive, Kaggle)
        self._resolved: set[str] = set()

    def _get(self, path: str) -> RemoteEntry:
        entry = self._entries[path]
        if self._resolver is not None and path not in self._resolved:
            self._resolver(entry)
            self._resolved.add(path)
        return entry

    def walk(self) -> list[Entry]:
        return [Entry(e.path, e.size, version=e.version)
                for e in sorted(self._entries.values(), key=lambda e: e.path)]

    def url_of(self, path: str) -> str:
        return self._get(path).url

    def _size(self, entry: RemoteEntry) -> int | None:
        if entry.size is None:
            entry.size = self.client.head(entry.url).size
        return entry.size

    def range_ok(self, path: str) -> bool:
        entry = self._get(path)
        ok = self._size(entry) is not None and self.client.supports_range(entry.url)
        if not ok:
            self.info.range_supported = False
        elif self.info.range_supported is None:
            self.info.range_supported = True
        return ok

    def open(self, path: str) -> IO[bytes]:
        from datagate.connectors.remote.remote_file import RemoteFile

        entry = self._get(path)
        if self.range_ok(path):
            self.info.access_modes.setdefault(path, AccessMode.RANGE_READ)
            assert entry.size is not None
            return io.BufferedReader(RemoteFile(self.client, entry.url, entry.size, name=path),
                                     buffer_size=256 * 1024)
        self.info.access_modes[path] = AccessMode.STREAM
        return io.BufferedReader(self.client.open_stream(entry.url), buffer_size=64 * 1024)

    def open_seekable(self, path: str) -> IO[bytes] | str:
        from datagate.connectors.remote.remote_file import RemoteFile

        entry = self._get(path)
        if self.range_ok(path):
            self.info.access_modes[path] = AccessMode.RANGE_READ
            assert entry.size is not None
            return cast(IO[bytes], RemoteFile(self.client, entry.url, entry.size, name=path))
        return self.stage(path)

    def stage(self, path: str) -> str:
        """Bounded ephemeral download for hosts without Range support."""
        entry = self._get(path)
        size = self._size(entry)
        remaining = self.client.budget.remaining_bytes
        if size is not None and remaining is not None and size > remaining:
            raise RangeUnsupportedAndTooLarge(
                f"{path} needs random access ({size / 1e6:.1f} MB) but the host does not support Range "
                f"requests and only {remaining / 1e6:.1f} MB of download budget remains",
                hint="raise --max-download-mb, or use --inspect-only to preview without downloading",
            )
        self.info.access_modes[path] = AccessMode.BOUNDED_TEMP
        target = self.staging.new_path(Path(path).name)
        try:
            with self.client.open_stream(entry.url) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        except BudgetExhausted as exc:
            target.unlink(missing_ok=True)
            raise RangeUnsupportedAndTooLarge(
                f"{path} could not be staged within the download budget",
                hint="raise --max-download-mb, or use --inspect-only",
            ) from exc
        return str(target)


def _unsafe_member(name: str) -> bool:
    p = name.replace("\\", "/")
    return p.startswith("/") or any(part == ".." for part in p.split("/")) or ":" in p.split("/")[0]


def unsafe_member(name: str) -> bool:
    return _unsafe_member(name)
