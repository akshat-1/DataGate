"""Cloud object stores (s3://, gs://, az://) through fsspec: read-only, metered, range-based.

Credentials come only from each SDK's default chain (AWS env/profile/instance role, gcloud ADC, Azure env/CLI);
`remote.anon: true` (or `--anon`) reads public buckets without credentials. Files are read with byte-range requests
through the same `RemoteFile` cache as HTTP, so Parquet footers, ZIP directories and tar indexes cost only the
bytes they touch, and every byte is charged to the download budget before it is fetched.
"""

from __future__ import annotations

import fnmatch
import importlib
import importlib.util
import io
from pathlib import PurePosixPath
from typing import IO, Any, cast
from urllib.parse import urlsplit

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TreeDatasetAdapter
from datagate.connectors.filetree import Entry, FileTree, TreeInfo
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.remote_file import RemoteFile
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import (
    AuthRequired,
    DatasetLayoutError,
    PrivateOrDeleted,
    RemoteAccessError,
    UsageError,
)
from datagate.core.models import AccessMode
from datagate.core.records import EventSink
from datagate.core.scrub import scrub_url

MAX_OBJECTS = 200_000
CLOUD_HINT = "install the extra: pip install 'datagate[cloud]'"
# scheme -> (python module providing it, fsspec protocol)
BACKENDS = {"s3": ("s3fs", "s3"), "gs": ("gcsfs", "gcs"), "gcs": ("gcsfs", "gcs"),
            "az": ("adlfs", "az"), "abfs": ("adlfs", "abfs"), "abfss": ("adlfs", "abfss")}


def _filesystem(scheme: str, anon: bool) -> Any:
    module, protocol = BACKENDS[scheme]
    if importlib.util.find_spec(module) is None:
        raise UsageError(f"{scheme}:// needs the '{module}' package", hint=CLOUD_HINT)
    import fsspec

    kwargs: dict[str, Any] = {}
    if anon:
        kwargs = {"anon": True} if protocol in ("s3", "az", "abfs", "abfss") else {"token": "anon"}
    return fsspec.filesystem(protocol, **kwargs)


def _map_error(exc: Exception, where: str) -> Exception:
    if isinstance(exc, PermissionError):
        return PrivateOrDeleted(f"access denied for {where}",
                                hint="check the SDK credentials (AWS_PROFILE, gcloud ADC, Azure login), "
                                     "or pass --anon for a public bucket")
    if isinstance(exc, FileNotFoundError):
        return DatasetLayoutError(f"no objects found at {where}")
    name = type(exc).__name__
    if "Credential" in name or "NoCredentials" in name or "Auth" in name:
        return AuthRequired(f"no cloud credentials available for {where}",
                            hint="configure the provider's default credential chain, or pass --anon for public data")
    return RemoteAccessError(f"cloud storage error for {where}: {name}")


def _version_of(meta: dict[str, Any]) -> str | None:
    """Object change token from an fsspec listing: ETag (s3/az), md5/generation (gcs), else modification time."""
    for key in ("ETag", "etag", "md5Hash", "generation", "version_id", "VersionId"):
        value = meta.get(key)
        if value:
            return f"{key.lower()}={str(value).strip()}"
    for key in ("LastModified", "last_modified", "mtime", "updated", "created"):
        value = meta.get(key)
        if value:
            return f"modified={value}"
    return None


class FsRangeClient:
    """The slice of HttpClient that RemoteFile needs, over an fsspec filesystem."""

    def __init__(self, fs: Any, budget: Budget) -> None:
        self.fs = fs
        self.budget = budget
        self.request_count = 0

    def fetch_range(self, path: str, start: int, end_inclusive: int) -> bytes:
        n = end_inclusive - start + 1
        if n <= 0:
            return b""
        self.budget.charge_bytes(n)
        self.request_count += 1
        try:
            data = self.fs.cat_file(path, start=start, end=end_inclusive + 1)
        except (OSError, ValueError) as exc:
            raise _map_error(exc, path) from exc
        return cast(bytes, data)


class CloudTree(FileTree):
    def __init__(self, fs: Any, root: str, budget: Budget, info: TreeInfo, *, patterns: list[str] | None = None,
                 single: bool = False) -> None:
        self.fs = fs
        self.root = root.rstrip("/")
        self.budget = budget
        self.info = info
        self.client = FsRangeClient(fs, budget)
        self._sizes: dict[str, int] = {}
        self._full: dict[str, str] = {}
        self.notes: list[str] = []
        self._versions: dict[str, str] = {}
        try:
            if single:
                listing = {self.root: fs.info(self.root)}
                base = str(PurePosixPath(self.root).parent)
            else:
                listing = fs.find(self.root, detail=True, maxdepth=None)
                base = self.root
        except (OSError, ValueError) as exc:
            raise _map_error(exc, info.display) from exc
        for full, meta in sorted(listing.items()):
            if meta.get("type", "file") != "file":
                continue
            rel = full[len(base):].lstrip("/") if full.startswith(base) else PurePosixPath(full).name
            if patterns and not any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(PurePosixPath(rel).name, p)
                                    for p in patterns):
                continue
            if len(self._sizes) >= MAX_OBJECTS:
                self.notes.append(f"listing truncated at {MAX_OBJECTS} objects")
                break
            self._sizes[rel] = int(meta.get("size") or 0)
            self._full[rel] = full
            token = _version_of(meta)
            if token:
                self._versions[rel] = token
        if not self._sizes:
            raise DatasetLayoutError(f"no objects found at {info.display}")
        info.total_bytes = sum(self._sizes.values())
        info.range_supported = True

    def walk(self) -> list[Entry]:
        return [Entry(p, s, version=self._versions.get(p)) for p, s in sorted(self._sizes.items())]

    def range_ok(self, path: str) -> bool:
        return True

    def url_of(self, path: str) -> str:
        return self._full[path]

    def _file(self, path: str, min_fetch: int) -> RemoteFile:
        self.info.access_modes.setdefault(path, AccessMode.RANGE_READ)
        return RemoteFile(cast(Any, self.client), self._full[path], self._sizes[path], name=path,
                          min_fetch=min_fetch)

    def open(self, path: str) -> IO[bytes]:
        return io.BufferedReader(self._file(path, 1024 * 1024), buffer_size=1024 * 1024)

    def open_seekable(self, path: str) -> IO[bytes] | str:
        return cast(IO[bytes], self._file(path, 64 * 1024))


def cloud_root(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in BACKENDS:
        raise UsageError(f"unsupported cloud scheme {scheme}://")
    root = f"{parts.netloc}{parts.path}".rstrip("/")
    if not parts.netloc:
        raise UsageError(f"missing bucket/container name in {scrub_url(url)}")
    return scheme, root


def open_cloud(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
               split_filter: list[str] | None = None) -> TreeDatasetAdapter:
    assert spec.url
    scheme, root = cloud_root(spec.url)
    fs = _filesystem(scheme, anon=cfg.raw.remote.anon)
    info = TreeInfo(provider="cloud", display=scrub_url(spec.url), is_remote=True)
    try:
        single = bool(fs.isfile(root))
    except (OSError, ValueError) as exc:
        raise _map_error(exc, info.display) from exc
    tree = CloudTree(fs, root, budget, info, patterns=cfg.raw.remote.files or None, single=single)
    adapter = TreeDatasetAdapter(tree, cfg, budget, events, staging, split_filter=split_filter)
    adapter.inferences.extend(tree.notes)
    return adapter
