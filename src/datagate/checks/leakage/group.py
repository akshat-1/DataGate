"""Group / entity leakage: the same user, patient, document, device or source appears in several splits."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath

from datagate.checks.base import AuditContext, Detector
from datagate.connectors.layout import order_splits
from datagate.core.determinism import h64
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import Modality, SampleChunk

DEFAULT_FILE_PATTERN = r"^(?P<g>[^_/]+)_"
MIN_GROUPS_FOR_HIGH = 10
MAX_NAMES = 50_000


class GroupLeakageDetector(Detector):
    group = "temporal_group"
    rules = ("GROUP_OVERLAP",)

    def __init__(self, *, critical_ratio: float, group_pattern: str | None, explicit_column: bool) -> None:
        self.critical_ratio = critical_ratio
        self.explicit_pattern = group_pattern is not None
        self.pattern = re.compile(group_pattern or DEFAULT_FILE_PATTERN)
        self.explicit_column = explicit_column
        self.counts: dict[str, Counter[int]] = {}
        self.examples: dict[tuple[str, int], str] = {}  # (split, group) -> first sample id
        self.names: dict[int, str] = {}
        self.source: str | None = None  # "column:<name>" | "filename"
        self.rows = 0
        self.matched = 0
        self.label_equal = 0
        self.timeseries = False

    def _groups_for(self, chunk: SampleChunk) -> list[str | None] | None:
        if chunk.group_ids is not None and chunk.roles.group:
            self.source = self.source or f"column:{chunk.roles.group}"
            return [None if v is None else str(v) for v in chunk.group_ids]
        file_based = chunk.table is None or chunk.roles.label == "<folder>"
        if not file_based:
            return None
        out: list[str | None] = []
        for sid in chunk.sample_ids:
            m = self.pattern.search(PurePosixPath(sid.split("!")[-1]).name)
            if m is None:
                out.append(None)
            elif "g" in m.groupdict():
                out.append(m.group("g"))
            else:
                out.append(m.group(1) if m.groups() else m.group(0))
        self.source = self.source or "filename"
        return out

    def observe(self, chunk: SampleChunk) -> None:
        groups = self._groups_for(chunk)
        if groups is None:
            return
        if chunk.modality == Modality.TIMESERIES:
            self.timeseries = True
        counts = self.counts.setdefault(chunk.split, Counter())
        labels = chunk.labels
        for i, g in enumerate(groups):
            self.rows += 1
            if g is None or g == "":
                continue
            self.matched += 1
            if labels is not None and labels[i] is not None and str(labels[i]).casefold() == g.casefold():
                self.label_equal += 1
            key = h64(g)
            counts[key] += 1
            if len(self.names) < MAX_NAMES:
                self.names.setdefault(key, g)
            self.examples.setdefault((chunk.split, key), chunk.sample_ids[i])

    def _filename_groups_plausible(self) -> bool:
        total = sum(sum(c.values()) for c in self.counts.values())
        if total == 0 or self.matched < 0.8 * self.rows:
            return False
        all_groups: Counter[int] = Counter()
        for c in self.counts.values():
            all_groups.update(c)
        n_groups = len(all_groups)
        return (n_groups >= 5 and total / n_groups >= 2 and max(all_groups.values()) < 0.5 * total
                and self.label_equal < 0.5 * total)

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        order = order_splits(list(self.counts))
        if len(order) < 2 or self.source is None:
            return []
        if self.timeseries and not self.explicit_column:
            return []  # series ids legitimately span a chronological split; temporal checks cover leakage
        filename = self.source == "filename"
        if filename and not self.explicit_pattern and not self._filename_groups_plausible():
            return []
        ref = order[0]
        ref_groups = self.counts[ref]
        out: list[Finding] = []
        for ev_split in order[1:]:
            ev_groups = self.counts[ev_split]
            shared = sorted(set(ref_groups) & set(ev_groups), key=lambda k: (-ev_groups[k], self.names.get(k, "")))
            if not shared:
                continue
            affected = sum(ev_groups[k] for k in shared)
            ev_total = sum(ev_groups.values())
            ratio = affected / max(1, ev_total)
            sev = Severity.CRITICAL if ratio > self.critical_ratio else Severity.HIGH
            notes: dict[str, str] = {}
            if filename and not self.explicit_pattern:
                sev = Severity.WARN
                notes["note"] = (f"groups inferred from file names with pattern {self.pattern.pattern!r}; "
                                 "set dataset.group_pattern or dataset.group_column to confirm")
            elif not filename and not self.explicit_column and len(ref_groups) < MIN_GROUPS_FOR_HIGH:
                sev = Severity.WARN
                notes["note"] = (f"only {len(ref_groups)} distinct groups in {ref}: this looks like a domain/source "
                                 "attribute rather than an entity id; set dataset.group_column to confirm")
            ev = [Evidence(sample_id=self.examples.get((ev_split, k), "?"), split=ev_split,
                           related_sample_id=self.examples.get((ref, k)), related_split=ref,
                           detail=f"group {self.names.get(k, hex(k))!r}: {ref_groups[k]} in {ref}, "
                                  f"{ev_groups[k]} in {ev_split}")
                  for k in shared[: ctx.max_evidence]]
            column = self.source.split(":", 1)[1] if self.source.startswith("column:") else "<filename>"
            out.append(make_finding(
                "GROUP_OVERLAP",
                f"{len(shared)} groups ({column}) occur in both {ref} and {ev_split}, covering {affected} "
                f"{ev_split} samples ({ratio:.1%})",
                affected_count=affected, total=ev_total, evidence=ev, severity=sev, max_evidence=ctx.max_evidence,
                scope=Scope(splits=(ref, ev_split), column=column),
                details={"shared_groups": len(shared), f"groups_in_{ref}": len(ref_groups),
                         f"groups_in_{ev_split}": len(ev_groups), "source": self.source, **notes},
            ))
        return out
