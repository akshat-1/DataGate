"""Direct HTTP/HTTPS connector: CSV/TSV/JSONL(.gz) streaming, Parquet range reads, ZIP/TAR archives."""

from __future__ import annotations

import gzip
import io
import re
from functools import partial
from pathlib import PurePosixPath
from typing import IO, Any, cast
from urllib.parse import unquote, urlsplit

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TarStreamAdapter, TreeDatasetAdapter
from datagate.connectors.filetree import (
    RemoteEntry,
    RemoteTree,
    TarIndexTooLarge,
    TarIndexTree,
    TreeInfo,
    ZipTree,
)
from datagate.connectors.layout import file_format
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.remote_file import RemoteFile
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import BudgetExhausted, UnsupportedSource
from datagate.core.models import AccessMode
from datagate.core.records import EventSink
from datagate.core.scrub import scrub_url

_CT_FORMATS = {
    "text/csv": "csv", "application/csv": "csv", "text/tab-separated-values": "tsv",
    "application/x-ndjson": "jsonl", "application/jsonl": "jsonl", "application/json-lines": "jsonl",
    "application/vnd.apache.parquet": "parquet", "application/x-parquet": "parquet",
    "application/zip": "zip", "application/x-zip-compressed": "zip", "application/x-tar": "tar",
}
_CD_NAME = re.compile(r"""filename\*?=(?:UTF-8'')?["']?([^"';]+)""", re.I)


def filename_for(url: str, content_disposition: str | None) -> str:
    if content_disposition:
        m = _CD_NAME.search(content_disposition)
        if m:
            return PurePosixPath(unquote(m.group(1))).name
    return PurePosixPath(unquote(urlsplit(url).path)).name or "download"


def sniff_magic(head: bytes) -> str | None:
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if len(head) > 262 and head[257:262] == b"ustar":
        return "tar"
    if head.startswith(b"\x1f\x8b"):
        try:
            inner = gzip.GzipFile(fileobj=io.BytesIO(head)).read(512)
        except (OSError, EOFError):
            inner = b""
        if len(inner) > 262 and inner[257:262] == b"ustar":
            return "tar"
        return "csv.gz"
    if head.startswith((b"BZh", b"\xfd7zXZ")):
        return "tar"
    return None


def open_http(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
              client: HttpClient, split_filter: list[str] | None = None) -> Any:
    assert spec.url
    from datagate.connectors.remote.webdataset import has_braces, open_webdataset

    if has_braces(spec.url):
        return open_webdataset(spec, cfg, budget, events, staging, client, split_filter)
    head = client.head(spec.url)
    return open_single_file(client, cfg, budget, events, staging, split_filter, provider="http",
                            display=scrub_url(spec.url), url=head.final_url or spec.url,
                            name=filename_for(head.final_url or spec.url, head.content_disposition),
                            size=head.size, content_type=head.content_type, accept_ranges=head.accept_ranges,
                            version=head.version)


def open_single_file(client: HttpClient, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
                     split_filter: list[str] | None, *, provider: str, display: str, url: str, name: str,
                     size: int | None, content_type: str | None, accept_ranges: bool,
                     version: str | None = None) -> Any:
    """Adapter for one remote file: tabular streams/range reads, ZIP via central directory, TAR streams."""
    fmt = file_format(name)
    if fmt in (None, "image", "text"):
        ct = (content_type or "").split(";")[0].strip().lower()
        fmt = _CT_FORMATS.get(ct, fmt)
    if not accept_ranges:
        client.note_range(url, False)  # don't probe: a probe GET would make the host push the whole body
    range_ok = size is not None and client.supports_range(url)
    if fmt in (None, "image", "text") and range_ok and size:
        fmt = sniff_magic(client.fetch_range(url, 0, min(1023, size - 1))) or fmt
    if fmt in (None, "image", "text"):
        raise UnsupportedSource(
            f"cannot tell the data format of {display} (name '{name}', type '{content_type}')",
            hint="link directly to a .csv/.tsv/.jsonl/.parquet/.zip/.tar(.gz) file",
        )
    if file_format(name) != fmt:
        name = f"{PurePosixPath(name).stem or 'data'}.{fmt}"
    info = TreeInfo(provider=provider, display=display, is_remote=True, total_bytes=size, range_supported=range_ok)
    if version:
        info.versions[name] = version
    tree = RemoteTree(client, [RemoteEntry(name, url, size, version=version)], staging, info)
    if fmt == "zip":
        if range_ok:
            assert size is not None
            info.access_modes[name] = AccessMode.RANGE_READ
            fileobj: Any = RemoteFile(client, url, size, name=name)
        else:
            fileobj = open(tree.stage(name), "rb")  # noqa: SIM115 - handle outlives this scope; closed by its owner
        return TreeDatasetAdapter(ZipTree(fileobj, budget, info), cfg, budget, events, staging,
                                  split_filter=split_filter)
    if fmt == "tar" and range_ok and name.lower().endswith(".tar"):
        assert size is not None
        try:
            tree_idx = TarIndexTree(cast(IO[bytes], RemoteFile(client, url, size, name=name)), budget, info)
        except (TarIndexTooLarge, BudgetExhausted):
            tree_idx = None
        if tree_idx is not None:
            info.access_modes[name] = AccessMode.RANGE_READ
            adapter = TreeDatasetAdapter(tree_idx, cfg, budget, events, staging, split_filter=split_filter)
            adapter.inferences.append("layout: uncompressed tar indexed over Range requests")
            return adapter
    if fmt == "tar":
        info.access_modes[name] = AccessMode.STREAM
        return TarStreamAdapter(partial(client.open_stream, url), "", cfg, budget, events, staging, info,
                                split_filter=split_filter)
    return TreeDatasetAdapter(tree, cfg, budget, events, staging, split_filter=split_filter)
