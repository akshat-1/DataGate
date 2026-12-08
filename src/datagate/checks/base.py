"""Detector protocol and shared audit context."""

from __future__ import annotations

from dataclasses import dataclass, field

from datagate.config.loader import ResolvedConfig
from datagate.core.models import Finding
from datagate.core.records import IngestEvent, SampleChunk


@dataclass
class AuditContext:
    cfg: ResolvedConfig
    split_counts: dict[str, int] = field(default_factory=dict)
    events: list[IngestEvent] = field(default_factory=list)
    bounded: bool = False
    expected_splits: list[str] = field(default_factory=list)
    expected_labels: int = 0

    @property
    def total(self) -> int:
        return sum(self.split_counts.values())

    @property
    def max_evidence(self) -> int:
        return self.cfg.raw.report.max_evidence


class Detector:
    group: str = "integrity"
    rules: tuple[str, ...] = ()

    def observe(self, chunk: SampleChunk) -> None:  # pragma: no cover - default no-op
        return None

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        raise NotImplementedError


class EvidenceBag:
    """Counts every hit but keeps only the first `cap` evidence entries (bounded memory)."""

    def __init__(self, cap: int = 50) -> None:
        self.cap = cap
        self.count = 0
        self.items: list[tuple[str, str | None, str | None]] = []  # (sample_id, split, detail)
        self.splits: set[str] = set()

    def add(self, sample_id: str, split: str | None, detail: str | None = None) -> None:
        self.count += 1
        if split:
            self.splits.add(split)
        if len(self.items) < self.cap:
            self.items.append((sample_id, split, detail))
