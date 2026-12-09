"""Normalized sample representation produced by every connector (local or remote)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import IO, Any

import pyarrow as pa


class Modality(str, Enum):
    TABULAR = "tabular"
    IMAGE = "image"
    TEXT = "text"
    TIMESERIES = "timeseries"


@dataclass
class ColumnRoles:
    label: str | None = None
    text: str | None = None
    id: str | None = None
    group: str | None = None
    timestamp: str | None = None
    image: str | None = None
    split: str | None = None

    def non_feature(self) -> set[str]:
        return {c for c in (self.label, self.text, self.id, self.group, self.timestamp, self.image, self.split) if c}


@dataclass
class PayloadRef:
    """Lazy reference to a sample payload (file in a FileTree, inline bytes, or inline text)."""

    kind: str  # "file" | "bytes" | "inline_text" | "row"
    path: str | None = None
    data: bytes | None = None
    size: int | None = None
    opener: Callable[[], IO[bytes]] | None = field(default=None, repr=False)

    def read_bytes(self, limit: int | None = None) -> bytes:
        if self.data is not None:
            return self.data
        if self.opener is None:
            raise ValueError("payload has no data and no opener")
        with self.opener() as fh:
            data = fh.read() if limit is None else fh.read(limit + 1)
        if limit is not None and len(data) > limit:
            raise ValueError(f"payload exceeds {limit} bytes")
        return data


@dataclass(frozen=True)
class Record:
    sample_id: str
    split: str
    modality: Modality
    payload_ref: PayloadRef | None
    label: Any
    metadata: dict[str, Any]
    group_id: Any
    timestamp: Any


@dataclass
class SampleChunk:
    """Columnar batch of samples from one split. `records()` yields the normalized Record contract."""

    split: str
    modality: Modality
    sample_ids: list[str]
    source_file: str
    roles: ColumnRoles = field(default_factory=ColumnRoles)
    labels: list[Any] | None = None
    table: pa.Table | None = None
    texts: list[str | None] | None = None
    images: list[PayloadRef] | None = None
    group_ids: list[Any] | None = None
    timestamps: list[Any] | None = None
    features: dict[str, list[Any]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def head(self, n: int) -> SampleChunk:
        """Return a chunk truncated to the first n samples (used to honour sample caps)."""
        if n >= len(self):
            return self

        def cut(values: list[Any] | None) -> list[Any] | None:
            return None if values is None else values[:n]

        return SampleChunk(
            split=self.split,
            modality=self.modality,
            sample_ids=self.sample_ids[:n],
            source_file=self.source_file,
            roles=self.roles,
            labels=cut(self.labels),
            table=None if self.table is None else self.table.slice(0, n),
            texts=cut(self.texts),
            images=cut(self.images),
            group_ids=cut(self.group_ids),
            timestamps=cut(self.timestamps),
            features={k: v[:n] for k, v in self.features.items()},
        )

    def select(self, idx: list[int], split: str | None = None) -> SampleChunk:
        """Rows `idx` (in that order) as a new chunk, optionally relabelled to another split."""

        def pick(values: list[Any] | None) -> list[Any] | None:
            return None if values is None else [values[i] for i in idx]

        return SampleChunk(
            split=split or self.split,
            modality=self.modality,
            sample_ids=[self.sample_ids[i] for i in idx],
            source_file=self.source_file,
            roles=self.roles,
            labels=pick(self.labels),
            table=None if self.table is None else self.table.take(pa.array(idx, type=pa.int64())),
            texts=pick(self.texts),
            images=pick(self.images),
            group_ids=pick(self.group_ids),
            timestamps=pick(self.timestamps),
            features={k: [v[i] for i in idx] for k, v in self.features.items()},
        )

    def records(self) -> Iterator[Record]:
        rows = self.table.to_pylist() if self.table is not None else None
        for i, sid in enumerate(self.sample_ids):
            if self.images is not None:
                ref: PayloadRef | None = self.images[i]
            elif self.texts is not None:
                ref = PayloadRef(kind="inline_text", data=(self.texts[i] or "").encode())
            else:
                ref = PayloadRef(kind="row", path=f"{self.source_file}#{i}")
            meta = rows[i] if rows is not None else {}
            yield Record(
                sample_id=sid,
                split=self.split,
                modality=self.modality,
                payload_ref=ref,
                label=self.labels[i] if self.labels is not None else None,
                metadata=meta,
                group_id=self.group_ids[i] if self.group_ids is not None else None,
                timestamp=self.timestamps[i] if self.timestamps is not None else None,
            )


@dataclass(frozen=True)
class IngestEvent:
    """Problem observed by a connector while reading (turned into findings by the files detector)."""

    rule_code: str
    path: str
    detail: str
    split: str | None = None
    sample_id: str | None = None


class EventSink:
    def __init__(self) -> None:
        self.events: list[IngestEvent] = []

    def emit(self, rule_code: str, path: str, detail: str, split: str | None = None,
             sample_id: str | None = None) -> None:
        self.events.append(IngestEvent(rule_code, path, detail, split, sample_id))
