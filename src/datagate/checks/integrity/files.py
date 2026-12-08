"""Turn connector ingest events (unreadable paths, empty files, bad rows, ...) into findings."""

from __future__ import annotations

from collections import defaultdict

from datagate.checks.base import AuditContext, Detector
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope
from datagate.core.records import IngestEvent
from datagate.core.rules import RULES

_SUMMARIES = {
    "ZERO_BYTE_FILE": "{n} empty (0-byte) file(s)",
    "UNREADABLE_PATH": "{n} path(s) could not be read",
    "MALFORMED_ROW": "{n} malformed record(s) could not be parsed",
    "ROW_TOO_LARGE": "{n} record(s) exceed the row size cap",
    "OVERSIZED_MEMBER": "{n} archive member(s) blocked by the size / compression-ratio guard",
    "BAD_TEXT_ENCODING": "{n} sample(s) or file(s) are not valid UTF-8",
}


class FilesDetector(Detector):
    group = "integrity"
    rules = tuple(_SUMMARIES)

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        grouped: dict[str, list[IngestEvent]] = defaultdict(list)
        for ev in ctx.events:
            if ev.rule_code in RULES:
                grouped[ev.rule_code].append(ev)
        out = []
        for code, events in sorted(grouped.items()):
            per_sample = all(e.sample_id for e in events)
            evidence = [Evidence(sample_id=e.sample_id or e.path, split=e.split, path=e.path, detail=e.detail)
                        for e in events]
            out.append(make_finding(
                code,
                _SUMMARIES.get(code, "{n} issue(s)").format(n=len(events)),
                affected_count=len(events),
                total=ctx.total if per_sample and ctx.total else None,
                evidence=evidence,
                scope=Scope(splits=tuple(sorted({e.split for e in events if e.split}))),
                max_evidence=ctx.max_evidence,
            ))
        return out
