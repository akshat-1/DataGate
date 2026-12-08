"""WebDataset shard sets: `https://host/shards/train-{0000..0099}.tar`.

Shards are visited in bit-reversal order of their index, so a bounded scan reads a few shards spread over the whole
set rather than the first ones. Inside a shard, members sharing a key (basename up to the first dot) form one sample:
`000123.jpg` + `000123.cls` -> an image with label. Each shard is a sequential tar stream (gzip allowed).
"""

from __future__ import annotations

import itertools
import json
import re
import tarfile
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import IMAGE_CHUNK, _Stop, zlib_error
from datagate.connectors.filetree import TreeInfo, unsafe_member
from datagate.connectors.layout import IMAGE_EXT, canonical_split, split_from_path
from datagate.connectors.readers import decode_text
from datagate.connectors.remote.budget import Budget, MeteredReader, Staging
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import BudgetExhausted, MemberTooLarge, RemoteAccessError, UsageError
from datagate.core.models import AccessMode, DatasetManifest, ManifestFile
from datagate.core.records import ColumnRoles, EventSink, Modality, PayloadRef, SampleChunk
from datagate.core.scrub import scrub_url

MAX_SHARDS = 100_000
_BRACE = re.compile(r"\{([^{}]*)\}")
_RANGE = re.compile(r"^(\d+)\.\.(\d+)$")
LABEL_EXTS = ("cls", "cls2", "class", "label", "target")
JSON_LABEL_KEYS = ("label", "class", "target", "category", "cls")
TEXT_EXTS = ("txt", "text", "caption")


def has_braces(url: str) -> bool:
    return any(_RANGE.match(m.group(1)) or "," in m.group(1) for m in _BRACE.finditer(unquote(url)))


def expand_braces(url: str, limit: int = MAX_SHARDS) -> list[str]:
    """Expand `{0000..0099}` (zero padding kept) and `{a,b}` groups; several groups form a cartesian product."""
    url = unquote(url)
    parts: list[list[str]] = []
    pos = 0
    literals: list[str] = []
    for m in _BRACE.finditer(url):
        body = m.group(1)
        rng = _RANGE.match(body)
        if rng:
            lo, hi = int(rng.group(1)), int(rng.group(2))
            if hi < lo:
                raise UsageError(f"empty shard range {{{body}}}")
            width = len(rng.group(1)) if rng.group(1).startswith("0") else 0
            if hi - lo + 1 > limit:
                raise UsageError(f"shard pattern expands to more than {limit} URLs")
            options = [str(i).zfill(width) for i in range(lo, hi + 1)]
        elif "," in body:
            options = body.split(",")
        else:
            continue
        literals.append(url[pos:m.start()])
        parts.append(options)
        pos = m.end()
    tail = url[pos:]
    out = []
    for combo in itertools.product(*parts):
        out.append("".join(lit + opt for lit, opt in zip(literals, combo, strict=True)) + tail)
        if len(out) > limit:
            raise UsageError(f"shard pattern expands to more than {limit} URLs")
    return out


def spread_order(n: int) -> list[int]:
    """0..n-1 in bit-reversal order: every prefix is spread evenly over the range."""
    if n <= 1:
        return list(range(n))
    bits = (n - 1).bit_length()
    return sorted(range(n), key=lambda i: int(format(i, f"0{bits}b")[::-1], 2))


def sample_key(name: str) -> tuple[str, str]:
    """WebDataset key/extension split: `dir/000123.seg.png` -> (`dir/000123`, `seg.png`)."""
    p = PurePosixPath(name)
    base, _, ext = p.name.partition(".")
    return str(p.parent / base) if str(p.parent) not in ("", ".") else base, ext.lower()


def _label_from(ext: str, data: bytes) -> str | None:
    if ext in LABEL_EXTS:
        text = data.decode("utf-8", "replace").strip()
        return text or None
    if ext == "json":
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return None
        if isinstance(obj, dict):
            for k in JSON_LABEL_KEYS:
                v = obj.get(k)
                if isinstance(v, str | int) and not isinstance(v, bool):
                    return str(v)
    return None


class WebDatasetAdapter:
    def __init__(self, client: HttpClient, shards: list[str], cfg: ResolvedConfig, budget: Budget,
                 events: EventSink, info: TreeInfo, *, split_filter: list[str] | None = None) -> None:
        self.client = client
        self.shards = shards
        self.cfg = cfg
        self.budget = budget
        self.events = events
        self.info = info
        self.split_filter = [canonical_split(s) for s in split_filter] if split_filter else None
        self.complete = True
        self.roles: ColumnRoles | None = None
        self.modality: Modality | None = None
        self.files_total = len(shards)
        self.files_scanned = 0
        self.inferences = [f"layout: WebDataset shard set ({len(shards)} shards; samples joined by key)"]

    def close(self) -> None:
        return None

    def _name(self, url: str) -> str:
        return PurePosixPath(urlsplit(url).path).name

    def describe(self, read_footers: bool = True) -> DatasetManifest:
        files = [ManifestFile(path=self._name(u), size=None, format="tar",
                              split=split_from_path(self._name(u)) or "train") for u in self.shards]
        return DatasetManifest(provider=self.info.provider, root=self.info.display, files=files,
                               splits=sorted({f.split for f in files if f.split}),
                               inferences=list(self.inferences))

    def iter_chunks(self) -> Iterator[SampleChunk]:
        order = spread_order(len(self.shards)) if self.budget.max_samples is not None else range(len(self.shards))
        if self.budget.max_samples is not None and len(self.shards) > 1:
            self.inferences.append("bounded scan: shards visited in evenly spaced order (bit-reversal of index)")
        try:
            for i in order:
                url = self.shards[i]
                split = split_from_path(self._name(url)) or "train"
                if self.split_filter and split not in self.split_filter:
                    continue
                if self.budget.samples_left == 0:
                    raise _Stop()
                self.files_scanned += 1
                self.info.access_modes.setdefault(self._name(url), AccessMode.STREAM)
                yield from self._shard(url, split)
            if self.files_scanned < len(self.shards) and self.split_filter is None:
                self.complete = False
        except (_Stop, BudgetExhausted):
            self.complete = False

    def _shard(self, url: str, split: str) -> Iterator[SampleChunk]:
        shard = self._name(url)
        stream = self.client.open_stream(url)
        pending: dict[str, Any] = {}
        batch: list[tuple[str, str | None, bytes | None, str | None]] = []
        any_label = False

        def flush_sample() -> None:
            nonlocal any_label
            if not pending:
                return
            key = pending["key"]
            sid = f"{shard}!{key}"
            any_label = any_label or pending.get("label") is not None
            if "image" in pending or "text" in pending:
                batch.append((sid, pending.get("label"), pending.get("image"), pending.get("text")))
            pending.clear()

        try:
            with tarfile.open(fileobj=stream, mode="r|*") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    if unsafe_member(member.name):
                        self.events.emit("UNREADABLE_PATH", f"{shard}!{member.name}", "unsafe member path (skipped)")
                        continue
                    key, ext = sample_key(member.name)
                    if pending and pending["key"] != key:
                        flush_sample()
                        if len(batch) >= IMAGE_CHUNK:
                            yield from self._emit(split, batch, any_label)
                            batch = []
                    pending.setdefault("key", key)
                    try:
                        self.budget.check_member(member.name, member.size)
                    except MemberTooLarge as exc:
                        self.events.emit("OVERSIZED_MEMBER", f"{shard}!{member.name}", exc.reason, split)
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    data = MeteredReader(fh, member.name, self.budget.max_member_bytes).read()
                    last = ext.rsplit(".", 1)[-1]
                    if f".{last}" in IMAGE_EXT and "image" not in pending:
                        pending["image"] = data
                    elif last in TEXT_EXTS and "text" not in pending:
                        text, issue = decode_text(data)
                        if issue:
                            self.events.emit("BAD_TEXT_ENCODING", f"{shard}!{member.name}", issue, split)
                        pending["text"] = text
                    else:
                        label = _label_from(last, data)
                        if label is not None and "label" not in pending:
                            pending["label"] = label
                flush_sample()
        except (_Stop, BudgetExhausted):
            raise
        except (tarfile.TarError, EOFError, OSError, RemoteAccessError, zlib_error()) as exc:
            if self.budget.exhausted:
                raise BudgetExhausted(self.budget.exhausted_reason or "byte cap reached") from exc
            self.events.emit("UNREADABLE_PATH", shard, f"tar stream error: {exc}"[:200])
        finally:
            stream.close()
        if batch:
            yield from self._emit(split, batch, any_label)

    def _emit(self, split: str, batch: list[tuple[str, str | None, bytes | None, str | None]],
              any_label: bool) -> Iterator[SampleChunk]:
        images = [b for b in batch if b[2] is not None]
        texts = [b for b in batch if b[2] is None]
        for group, kind in ((images, Modality.IMAGE), (texts, Modality.TEXT)):
            if not group:
                continue
            roles = ColumnRoles(label="<.cls>" if any_label else None)
            ids = [s for s, _, _, _ in group]
            labels = [lab for _, lab, _, _ in group] if any_label else None
            if kind == Modality.IMAGE:
                chunk = SampleChunk(split=split, modality=kind, sample_ids=ids, source_file=self.info.display,
                                    roles=roles, labels=labels,
                                    images=[PayloadRef(kind="bytes", data=d or b"", size=len(d or b""), path=s)
                                            for s, _, d, _ in group])
            else:
                chunk = SampleChunk(split=split, modality=kind, sample_ids=ids, source_file=self.info.display,
                                    roles=roles, labels=labels, texts=[t for _, _, _, t in group])
            self.modality = self.modality or kind
            self.roles = self.roles or roles
            allowed = self.budget.take_samples(len(chunk))
            if allowed < len(chunk):
                self.complete = False
            if allowed == 0:
                raise _Stop()
            yield chunk.head(allowed)


def open_webdataset(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
                    client: HttpClient, split_filter: list[str] | None = None) -> WebDatasetAdapter:
    assert spec.url
    shards = expand_braces(spec.url)
    info = TreeInfo(provider="http", display=scrub_url(spec.url), is_remote=True)
    return WebDatasetAdapter(client, shards, cfg, budget, events, info, split_filter=split_filter)
