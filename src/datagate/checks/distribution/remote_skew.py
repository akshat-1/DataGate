"""Bounded-scan representativeness: did the sample we read look like the dataset we were told about?"""

from __future__ import annotations

from collections import Counter

from datagate.checks.base import AuditContext, Detector
from datagate.core.findings import make_finding
from datagate.core.models import Finding, Scope
from datagate.core.records import SampleChunk

RUN_RATIO = 0.2  # observed label runs below this fraction of the random-order expectation = sorted input
MIN_RUN_SAMPLES = 50
MIN_SINGLE_CLASS = 20


class RemoteSkewDetector(Detector):
    group = "distribution"
    rules = ("REMOTE_SAMPLING_SKEW",)

    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = {}
        self.runs: Counter[str] = Counter()
        self.last: dict[str, str] = {}

    def observe(self, chunk: SampleChunk) -> None:
        c = self.counts.setdefault(chunk.split, Counter())
        if chunk.labels is None:
            return
        for v in chunk.labels:
            if v is None:
                continue
            key = str(v)
            c[key] += 1
            if self.last.get(chunk.split) != key:
                self.runs[chunk.split] += 1
                self.last[chunk.split] = key

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        if not ctx.bounded:
            return []
        reasons: list[str] = []
        details: dict[str, object] = {}
        missing = [s for s in ctx.expected_splits if s not in self.counts or not ctx.split_counts.get(s)]
        if missing:
            reasons.append(f"split(s) {', '.join(missing)} listed in the source but no samples were read")
            details["unsampled_splits"] = missing
        observed = set().union(*self.counts.values()) if self.counts else set()
        if ctx.expected_labels > 2 and len(observed) <= 2:
            reasons.append(f"only {len(observed)} of {ctx.expected_labels} classes were observed")
            details["classes_observed"] = len(observed)
            details["classes_expected"] = ctx.expected_labels
        elif len(observed) == 1 and sum(sum(c.values()) for c in self.counts.values()) >= MIN_SINGLE_CLASS:
            reasons.append(f"every sampled item has the same label {next(iter(observed))!r}")
            details["classes_observed"] = 1
        runs: dict[str, dict[str, float]] = {}
        for split, counts in self.counts.items():
            n = sum(counts.values())
            if n < MIN_RUN_SAMPLES or len(counts) < 2:
                continue
            expected = 1 + (n * n - sum(v * v for v in counts.values())) / n
            if self.runs[split] < RUN_RATIO * expected:
                runs[split] = {"runs": self.runs[split], "expected_if_shuffled": round(expected, 1)}
        if runs:
            reasons.append("labels arrive in long same-class runs (" + ", ".join(
                f"{s}: {int(v['runs'])} runs vs ~{v['expected_if_shuffled']:.0f} expected" for s, v in sorted(runs.items()))
                + "), typical of a source sorted by class")
            details["label_runs"] = runs
        if not reasons:
            return []
        return [make_finding(
            "REMOTE_SAMPLING_SKEW",
            "the bounded sample may not represent the dataset: " + "; ".join(reasons),
            affected_count=ctx.total, total=ctx.total, details=details,
            scope=Scope(splits=tuple(sorted(self.counts))),
        )]
