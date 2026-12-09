"""`datagate fix`: turn leakage findings into an exclusion list, a leak-free split manifest and code patches.

Nothing is modified in place. Outputs go to `--out-dir`; `datagate audit --manifest ... --exclude ...` applies them
virtually so the fix can be verified before anyone moves files.

Strategies
* dedup: keep the official splits, exclude the duplicate copies that cross splits (keep side chosen by `--keep`).
* group: re-split whole units (duplicate clusters joined with group ids) by stratified greedy bin-packing.
* time:  chronological cutoffs at the target ratios, optional embargo gap after each cutoff.
* auto:  time when temporal leakage was found, group for group leakage, dedup for duplicates only.
Identical content with conflicting labels is always excluded.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from datagate.checks.base import AuditContext, Detector
from datagate.checks.leakage.group import GroupLeakageDetector
from datagate.checks.leakage.near import ImageNearDuplicateDetector, TextNearDuplicateDetector
from datagate.checks.leakage.store import FingerprintStore
from datagate.checks.leakage.temporal import to_epoch
from datagate.config.loader import ResolvedConfig
from datagate.connectors.layout import order_splits
from datagate.core.determinism import h64
from datagate.core.engine import ScanHooks, run_audit
from datagate.core.errors import UsageError
from datagate.core.models import AuditReport, Finding
from datagate.core.records import SampleChunk
from datagate.remediation.overrides import MANIFEST_COLUMNS

STRATEGIES = ("auto", "group", "time", "dedup")
TEMPORAL_RULES = {"TEMPORAL_OVERLAP", "TEMPORAL_WINDOW_OVERLAP"}
GROUP_RULES = {"GROUP_OVERLAP"}
DUP_RULES = {"EXACT_DUP_CROSS_SPLIT", "NEAR_DUP_IMAGE_CROSS_SPLIT", "NEAR_DUP_TEXT_CROSS_SPLIT",
             "TABULAR_ROW_DUP_CROSS_SPLIT", "CONFLICTING_LABEL_DUP", "SEMANTIC_DUP_CROSS_SPLIT"}
MIN_TIME_PARSE = 0.95
DAY = 86_400.0


class _Recorder(Detector):
    """Per-sample split / label / group / timestamp, aligned with the fingerprint store's order."""

    group = "integrity"
    rules = ()

    def __init__(self, grouper: GroupLeakageDetector) -> None:
        self.grouper = grouper
        self.ids: list[str] = []
        self.splits: list[str] = []
        self.labels: list[str | None] = []
        self.groups: list[str | None] = []
        self.times: list[np.ndarray] = []
        self.numeric_time = False

    def observe(self, chunk: SampleChunk) -> None:
        n = len(chunk)
        self.ids.extend(chunk.sample_ids)
        self.splits.extend([chunk.split] * n)
        self.labels.extend(None if v is None else str(v) for v in (chunk.labels or [None] * n))
        groups = self.grouper._groups_for(chunk)
        self.grouper.observe(chunk)
        self.groups.extend(groups if groups is not None else [None] * n)
        ts = chunk.roles.timestamp
        if chunk.table is not None and ts is not None and ts in chunk.table.column_names:
            col = chunk.table.column(chunk.table.column_names.index(ts))
            self.numeric_time = self.numeric_time or pa.types.is_integer(col.type) or pa.types.is_floating(col.type)
            self.times.append(to_epoch(col))
        else:
            self.times.append(np.full(n, np.nan))

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        return []

    def time_array(self) -> np.ndarray:
        return np.concatenate(self.times) if self.times else np.zeros(0)

    def usable_groups(self) -> list[str | None]:
        g = self.grouper
        if g.source is None:
            return [None] * len(self.ids)
        if g.source == "filename" and not g.explicit_pattern and not g._filename_groups_plausible():
            return [None] * len(self.ids)
        return self.groups


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, a: int) -> int:
        p = self.parent
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return int(root)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def components(self, members: list[int]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for i in members:
            out[self.find(i)].append(i)
        return out


@dataclass
class FixPlan:
    source: str
    strategy: str
    splits: list[str]
    ratios: dict[str, float]
    ids: list[str]
    original: list[str]
    new: list[str]  # "" = excluded
    reasons: list[str]
    complete: bool
    notes: list[str] = field(default_factory=list)

    @property
    def excluded(self) -> list[int]:
        return [i for i, s in enumerate(self.new) if not s]

    @property
    def moved(self) -> list[int]:
        return [i for i, (a, b) in enumerate(zip(self.original, self.new, strict=True)) if b and a != b]

    def summary(self) -> dict[str, Any]:
        sizes = Counter(s for s in self.new if s)
        reasons = Counter(self.reasons[i] for i in self.excluded)
        return {
            "source": self.source, "strategy": self.strategy, "complete_scan": self.complete,
            "samples": len(self.ids), "moved": len(self.moved), "excluded": len(self.excluded),
            "excluded_by_reason": dict(sorted(reasons.items())),
            "split_sizes": {s: sizes.get(s, 0) for s in self.splits},
            "target_ratios": {s: round(r, 4) for s, r in self.ratios.items()},
            "notes": self.notes,
        }


def parse_ratios(text: str | None) -> list[float] | None:
    if not text:
        return None
    try:
        values = [float(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise UsageError(f"bad --ratios '{text}'", hint="e.g. 0.8,0.1,0.1") from exc
    if len(values) < 2 or any(v <= 0 for v in values):
        raise UsageError("--ratios needs at least two positive numbers", hint="e.g. 0.8,0.2")
    total = sum(values)
    return [v / total for v in values]


def choose_strategy(strategy: str, findings: list[Finding], times_ok: bool) -> str:
    if strategy != "auto":
        return strategy
    rules = {f.rule_code for f in findings}
    if rules & TEMPORAL_RULES and times_ok:
        return "time"
    if rules & GROUP_RULES:
        return "group"
    return "dedup"


def plan_fix(target: str, cfg: ResolvedConfig, *, strategy: str = "auto", ratios: list[float] | None = None,
             keep: str = "train", embargo: float = 0.0, report: AuditReport | None = None,
             split_filter: list[str] | None = None) -> tuple[FixPlan, AuditReport]:
    if strategy not in STRATEGIES:
        raise UsageError(f"unknown --strategy {strategy}", hint=", ".join(STRATEGIES))
    if keep not in ("train", "eval"):
        raise UsageError("--keep must be 'train' or 'eval'")
    ds = cfg.raw.dataset
    grouper = GroupLeakageDetector(critical_ratio=1.0, group_pattern=ds.group_pattern,
                                   explicit_column=ds.group_column is not None)
    recorder = _Recorder(grouper)
    hooks = ScanHooks(extra=[recorder])
    scanned = run_audit(target, cfg, split_filter=split_filter, hooks=hooks)
    findings = (report or scanned).findings
    store = next((d for d in hooks.detectors if isinstance(d, FingerprintStore)), None)
    n = len(recorder.ids)
    if store is not None and store.sample_ids != recorder.ids:  # pragma: no cover - both observe the same chunks
        raise AssertionError("fingerprint store and recorder are out of step")

    times = recorder.time_array()
    times_ok = n > 0 and float(np.isfinite(times).mean()) >= MIN_TIME_PARSE
    chosen = choose_strategy(strategy, findings, times_ok)
    if chosen == "time" and not times_ok:
        raise UsageError("the time strategy needs a parseable timestamp column for at least 95% of samples",
                         hint="set dataset.timestamp_column (or --time-column), or use --strategy group")

    current = order_splits(sorted(set(recorder.splits)))
    names, target_ratios = _targets(current, recorder.splits, ratios, chosen)

    dup = _UnionFind(n)
    content_groups: dict[int, list[int]] = defaultdict(list)
    if store is not None:
        content = store.content.view()
        valid = store.valid.view()
        short = store.short.view()
        for i in range(n):
            if valid[i] and not short[i]:
                content_groups[int(content[i])].append(i)
        for members in content_groups.values():
            for j in members[1:]:
                dup.union(members[0], j)
        for det in hooks.detectors:
            pairs = getattr(det, "pairs", None)
            if isinstance(det, ImageNearDuplicateDetector | TextNearDuplicateDetector) and pairs is not None:
                for a, b in zip(*pairs, strict=True):
                    dup.union(int(a), int(b))

    new = list(recorder.splits)
    reasons = ["unchanged"] * n
    # identical content with different labels: no split can make that sample trustworthy
    for members in content_groups.values():
        labels = {recorder.labels[i] for i in members if recorder.labels[i] is not None}
        if len(members) > 1 and len(labels) > 1:
            for i in members:
                new[i], reasons[i] = "", "conflicting labels for identical content"
    alive = [i for i in range(n) if new[i]]

    notes: list[str] = []
    if chosen == "group":
        units = _UnionFind(n)
        units.parent = dup.parent.copy()
        first: dict[str, int] = {}
        for i, g in enumerate(recorder.usable_groups()):
            if g:
                if g in first:
                    units.union(first[g], i)
                else:
                    first[g] = i
        _assign_units(units.components(alive), names, target_ratios, recorder, new, reasons, cfg.raw.seed)
        notes.append(f"{len(units.components(alive))} units (duplicate clusters joined with groups) re-split")
    elif chosen == "time":
        _assign_time(alive, times, names, target_ratios, recorder, new, reasons,
                     embargo * (1.0 if recorder.numeric_time else DAY))
        if embargo:
            notes.append(f"embargo of {embargo:g} {'units' if recorder.numeric_time else 'days'} after each cutoff")

    # duplicates that still cross splits: keep one side
    order = {s: k for k, s in enumerate(names)}
    for members in dup.components([i for i in range(n) if new[i]]).values():
        sides = {new[i] for i in members}
        if len(sides) < 2:
            continue
        keep_side = (min if keep == "train" else max)(sides, key=lambda s: order.get(s, 99))
        for i in members:
            if new[i] != keep_side:
                new[i], reasons[i] = "", f"duplicate of a sample kept in {keep_side}"

    if not hooks.complete:
        notes.append("the scan was bounded: samples that were not read are not covered by these files; re-run "
                     "with --full-stream before relying on them")
    plan = FixPlan(source=scanned.target, strategy=chosen, splits=names, ratios=dict(zip(names, target_ratios,
                   strict=True)), ids=recorder.ids, original=recorder.splits, new=new, reasons=reasons,
                   complete=hooks.complete, notes=notes)
    return plan, scanned


def _targets(current: list[str], splits: list[str], ratios: list[float] | None,
             strategy: str) -> tuple[list[str], list[float]]:
    if ratios is None:
        if strategy in ("group", "time") and len(current) < 2:
            raise UsageError("the dataset has a single split; pass --ratios to create train/eval splits",
                             hint="e.g. --ratios 0.8,0.2")
        counts = Counter(splits)
        total = sum(counts.values()) or 1
        return current, [counts[s] / total for s in current]
    if len(ratios) == len(current) and len(current) > 1:
        return current, ratios
    names = ["train", "test"] if len(ratios) == 2 else ["train", "val", "test"] + [
        f"split{k}" for k in range(3, len(ratios))]
    return names[: len(ratios)], ratios


def _assign_units(units: dict[int, list[int]], names: list[str], ratios: list[float], rec: _Recorder,
                  new: list[str], reasons: list[str], seed: int) -> None:
    total = sum(len(m) for m in units.values())
    label_totals = Counter(rec.labels[i] for m in units.values() for i in m)
    size = dict.fromkeys(names, 0)
    per_label: dict[str, Counter[str | None]] = {s: Counter() for s in names}
    target = {s: max(r * total, 1e-9) for s, r in zip(names, ratios, strict=True)}
    ordered = sorted(units.values(), key=lambda m: (-len(m), h64(rec.ids[min(m)], seed=seed)))
    for members in ordered:
        labels = Counter(rec.labels[i] for i in members)
        best, best_score = names[0], -math.inf
        for s, r in zip(names, ratios, strict=True):
            score = (target[s] - size[s]) / target[s]
            for lab, c in labels.items():
                want = max(r * label_totals[lab], 1e-9)
                score += (c / len(members)) * (want - per_label[s][lab]) / want
            if score > best_score + 1e-12:
                best, best_score = s, score
        size[best] += len(members)
        per_label[best].update(labels)
        for i in members:
            if new[i] != best:
                reasons[i] = f"re-split as one unit of {len(members)} (duplicates / shared group kept together)"
            elif len(members) > 1:
                reasons[i] = f"unit of {len(members)} kept together"
            new[i] = best


def _assign_time(alive: list[int], times: np.ndarray, names: list[str], ratios: list[float], rec: _Recorder,
                 new: list[str], reasons: list[str], embargo: float) -> None:
    timed = [i for i in alive if np.isfinite(times[i])]
    for i in set(alive) - set(timed):
        new[i], reasons[i] = "", "no parseable timestamp"
    timed.sort(key=lambda i: (times[i], rec.ids[i]))
    m = len(timed)
    bounds: list[int] = []
    acc = 0.0
    for r in ratios[:-1]:
        acc += r
        k = min(m, max(0, round(acc * m)))
        while 0 < k < m and times[timed[k]] == times[timed[k - 1]]:  # never split identical timestamps
            k += 1
        bounds.append(k)
    bounds.append(m)
    start = 0
    for s, end in zip(names, bounds, strict=True):
        for pos in range(start, end):
            i = timed[pos]
            if new[i] != s:
                reasons[i] = f"chronological split ({s})"
            new[i] = s
        start = max(start, end)
    if embargo > 0:
        for k, end in enumerate(bounds[:-1]):
            if end == 0 or end >= m:
                continue
            cutoff = times[timed[end - 1]]
            for pos in range(end, m):
                i = timed[pos]
                if times[i] > cutoff + embargo:
                    break
                new[i], reasons[i] = "", f"embargo after the {names[k]} cutoff"


# ---- outputs -----------------------------------------------------------------------------------
def write_outputs(plan: FixPlan, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"manifest": out_dir / "splits_manifest.csv", "exclude": out_dir / "exclude_ids.json",
             "summary": out_dir / "fix_summary.json"}
    with open(paths["manifest"], "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(MANIFEST_COLUMNS)
        for i in sorted(range(len(plan.ids)), key=lambda k: plan.ids[k]):
            w.writerow([plan.ids[i], plan.original[i], plan.new[i], plan.reasons[i]])
    excluded = sorted(plan.excluded, key=lambda k: plan.ids[k])
    paths["exclude"].write_text(json.dumps({
        "generated_by": "datagate fix", "source": plan.source, "strategy": plan.strategy,
        "complete_scan": plan.complete, "exclude": [plan.ids[i] for i in excluded],
        "reasons": {plan.ids[i]: plan.reasons[i] for i in excluded},
    }, indent=2), encoding="utf-8")
    paths["summary"].write_text(json.dumps(plan.summary(), indent=2), encoding="utf-8")
    return paths
