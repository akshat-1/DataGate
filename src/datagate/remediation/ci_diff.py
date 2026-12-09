"""Compare two audits for CI: what is new, worse, fixed, and whether the dataset change looks like benign growth.

Findings are matched on a stable key (rule code + scope: splits, column, file), never on evidence ids, which change
whenever data is added. Within one key, findings are paired by severity and size.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datagate.core.errors import UsageError
from datagate.core.models import AuditReport, Category, CoverageBadge, Finding, Severity

RATIO_ABS = 0.005  # +0.5 percentage points ...
RATIO_REL = 0.20  # ... and +20 % relative, both needed for "worsened"
BENIGN_TVD = 0.05
DEFAULT_BALANCE_TVD = 0.10
DEFAULT_FAIL_ON = "new:HIGH,schema-change"


@dataclass
class FindingChange:
    status: str  # new | worsened | resolved | improved | unchanged
    key: str
    base: Finding | None
    new: Finding | None

    @property
    def finding(self) -> Finding:
        f = self.new or self.base
        assert f is not None
        return f


@dataclass
class SplitDelta:
    split: str
    base_samples: int | None
    new_samples: int | None
    label_tvd: float | None
    added_columns: list[str] = field(default_factory=list)
    removed_columns: list[str] = field(default_factory=list)
    dtype_changes: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def schema_changed(self) -> bool:
        return bool(self.added_columns or self.removed_columns or self.dtype_changes)


@dataclass
class DiffResult:
    base_target: str
    new_target: str
    changes: list[FindingChange]
    splits: list[SplitDelta]
    leakage_base: int
    leakage_new: int
    bounded: bool
    benign_growth: bool
    failures: list[str] = field(default_factory=list)

    def by_status(self, status: str) -> list[FindingChange]:
        return [c for c in self.changes if c.status == status]

    @property
    def exit_code(self) -> int:
        return 1 if self.failures else 0


def stable_key(f: Finding) -> str:
    return f"{f.rule_code}|{f.scope.key()}"


def load_report(path: Path) -> AuditReport | None:
    """A DataGate report JSON, or None when the file is something else (e.g. a JSON dataset)."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict) or "schema_version" not in obj or "findings" not in obj:
        return None
    return AuditReport.model_validate(obj)


def _ratio(f: Finding, total: int) -> float | None:
    if f.affected_ratio is not None:
        return f.affected_ratio
    return f.affected_count / total if total > 0 else None


def _compare(base: Finding, new: Finding, base_total: int, new_total: int) -> str:
    if new.severity.rank > base.severity.rank:
        return "worsened"
    if new.severity.rank < base.severity.rank:
        return "improved"
    rb, rn = _ratio(base, base_total), _ratio(new, new_total)
    if rb is not None and rn is not None:
        delta = rn - rb
        if delta > RATIO_ABS and (rb == 0 or delta / rb > RATIO_REL):
            return "worsened"
        if -delta > RATIO_ABS and (rb == 0 or -delta / rb > RATIO_REL):
            return "improved"
    return "unchanged"


def _order(f: Finding) -> tuple[int, int, str]:
    return (-f.severity.rank, -f.affected_count, f.summary)


def match_findings(base: AuditReport, new: AuditReport) -> list[FindingChange]:
    groups_b: dict[str, list[Finding]] = defaultdict(list)
    groups_n: dict[str, list[Finding]] = defaultdict(list)
    for f in base.findings:
        groups_b[stable_key(f)].append(f)
    for f in new.findings:
        groups_n[stable_key(f)].append(f)
    out: list[FindingChange] = []
    for key in sorted(groups_b.keys() | groups_n.keys()):
        b = sorted(groups_b.get(key, []), key=_order)
        n = sorted(groups_n.get(key, []), key=_order)
        for i in range(max(len(b), len(n))):
            fb = b[i] if i < len(b) else None
            fn = n[i] if i < len(n) else None
            if fb is None:
                out.append(FindingChange("new", key, None, fn))
            elif fn is None:
                out.append(FindingChange("resolved", key, fb, None))
            else:
                out.append(FindingChange(_compare(fb, fn, base.dataset.total_samples, new.dataset.total_samples),
                                         key, fb, fn))
    rank = {"new": 0, "worsened": 1, "resolved": 2, "improved": 3, "unchanged": 4}
    out.sort(key=lambda c: (rank[c.status], -c.finding.severity.rank, c.key))
    return out


def _tvd(a: dict[str, int], b: dict[str, int]) -> float | None:
    ta, tb = sum(a.values()), sum(b.values())
    if ta == 0 or tb == 0:
        return None
    return 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb) for k in a.keys() | b.keys())


def split_deltas(base: AuditReport, new: AuditReport) -> list[SplitDelta]:
    sb = {s.name: s for s in base.dataset.splits}
    sn = {s.name: s for s in new.dataset.splits}
    out = []
    for name in sorted(sb.keys() | sn.keys(), key=lambda s: ({"train": 0, "val": 1, "test": 2}.get(s, 9), s)):
        b, n = sb.get(name), sn.get(name)
        delta = SplitDelta(name, b.samples if b else None, n.samples if n else None,
                           _tvd(b.label_counts, n.label_counts) if b and n else None)
        if b and n and b.columns and n.columns:
            delta.added_columns = sorted(n.columns.keys() - b.columns.keys())
            delta.removed_columns = sorted(b.columns.keys() - n.columns.keys())
            delta.dtype_changes = {c: (b.columns[c], n.columns[c]) for c in sorted(b.columns.keys() & n.columns.keys())
                                   if b.columns[c] != n.columns[c]}
        out.append(delta)
    return out


def _leakage(report: AuditReport) -> int:
    return sum(1 for f in report.findings if f.category == Category.LEAKAGE)


def parse_fail_on(spec: str) -> list[tuple[str, Any]]:
    conditions: list[tuple[str, Any]] = []
    for raw in (p.strip() for p in spec.split(",")):
        if not raw:
            continue
        name, _, arg = raw.partition(":")
        name = name.lower()
        if name == "new":
            try:
                conditions.append(("new", Severity.parse(arg or "HIGH")))
            except ValueError as exc:
                raise UsageError(f"bad severity in --fail-on '{raw}'", hint="e.g. new:HIGH") from exc
        elif name == "balance-shift":
            try:
                conditions.append(("balance-shift", float(arg) if arg else DEFAULT_BALANCE_TVD))
            except ValueError as exc:
                raise UsageError(f"bad --fail-on threshold in '{raw}'", hint="e.g. balance-shift:0.1") from exc
        elif name in ("schema-change", "leakage-increase", "drift", "none"):
            conditions.append((name, None))
        else:
            raise UsageError(f"unknown --fail-on condition '{raw}'",
                             hint="use new:<SEVERITY>, schema-change, balance-shift[:TVD], leakage-increase, drift, "
                                  "or none")
    return conditions


def diff_reports(base: AuditReport, new: AuditReport, fail_on: str = DEFAULT_FAIL_ON) -> DiffResult:
    changes = match_findings(base, new)
    splits = split_deltas(base, new)
    lb, ln = _leakage(base), _leakage(new)
    regressions = [c for c in changes if c.status in ("new", "worsened")]
    grew = all(d.new_samples is not None and d.base_samples is not None and d.new_samples >= d.base_samples
               for d in splits if d.base_samples is not None) and any(
        (d.new_samples or 0) > (d.base_samples or 0) for d in splits)
    benign = (grew and all(d.label_tvd is None or d.label_tvd < BENIGN_TVD for d in splits)
              and not any(d.schema_changed for d in splits)
              and not any(c.finding.category == Category.LEAKAGE for c in regressions))
    result = DiffResult(
        base_target=base.target, new_target=new.target, changes=changes, splits=splits, leakage_base=lb,
        leakage_new=ln, bounded=_bounded(base) or _bounded(new), benign_growth=benign)
    for name, arg in parse_fail_on(fail_on):
        if name == "new":
            bad = [c for c in regressions if c.finding.severity.rank >= arg.rank]
            if bad:
                result.failures.append(f"{len(bad)} new or worsened finding(s) at {arg.value} or above")
        elif name == "schema-change":
            changed = [d.split for d in splits if d.schema_changed]
            gone = [d.split for d in splits if d.base_samples is not None and d.new_samples is None]
            if changed or gone:
                result.failures.append("schema changed in " + ", ".join(changed + [f"{g} (split removed)"
                                                                                    for g in gone]))
        elif name == "balance-shift":
            shifted = [f"{d.split} (TVD {d.label_tvd:.2f})" for d in splits
                       if d.label_tvd is not None and d.label_tvd > arg]
            if shifted:
                result.failures.append(f"label balance shifted beyond {arg:g}: " + ", ".join(shifted))
        elif name == "leakage-increase" and ln > lb:
            result.failures.append(f"leakage findings went from {lb} to {ln}")
        elif name == "drift" and any(f.rule_code == "UPSTREAM_DRIFT" for f in new.findings):
            result.failures.append("upstream data changed behind the same source (UPSTREAM_DRIFT)")
    return result


def _bounded(report: AuditReport) -> bool:
    return report.coverage_badge in (CoverageBadge.BOUNDED, CoverageBadge.LOCAL_BOUNDED)


# ---- rendering -------------------------------------------------------------------------------
def _fmt_count(v: int | None) -> str:
    return "—" if v is None else f"{v:,}"


def _change_line(c: FindingChange) -> str:
    f = c.finding
    if c.status == "worsened" and c.base is not None and c.new is not None:
        extra = (f" ({c.base.severity.value} → {c.new.severity.value})" if c.base.severity != c.new.severity
                 else f" ({c.base.affected_count:,} → {c.new.affected_count:,} affected)")
    else:
        extra = ""
    return f"**{f.severity.value}** `{f.rule_code}` — {f.summary}{extra}"


def to_markdown(result: DiffResult, *, max_items: int = 25) -> str:
    verdict = "❌ **ci-diff failed**" if result.failures else "✅ **ci-diff passed**"
    lines = [f"## DataGate dataset diff — {verdict}", "",
             f"`{result.base_target}` → `{result.new_target}`", ""]
    if result.failures:
        lines += [f"- {f}" for f in result.failures] + [""]
    if result.benign_growth:
        lines += ["✓ Expected growth: more samples, stable label balance (TVD < 0.05), no schema change and no new "
                  "leakage.", ""]
    if result.bounded:
        lines += ["_At least one side is a bounded sample: ratios are estimates._", ""]
    lines += ["| split | base | new | Δ | label TVD | schema |", "|---|---:|---:|---:|---:|---|"]
    for d in result.splits:
        delta = (f"{d.new_samples - d.base_samples:+,}" if d.base_samples is not None and d.new_samples is not None
                 else "—")
        tvd = "—" if d.label_tvd is None else f"{d.label_tvd:.3f}"
        schema = []
        if d.added_columns:
            schema.append("+" + ", +".join(d.added_columns))
        if d.removed_columns:
            schema.append("−" + ", −".join(d.removed_columns))
        schema += [f"{c}: {a}→{b}" for c, (a, b) in d.dtype_changes.items()]
        lines.append(f"| {d.split} | {_fmt_count(d.base_samples)} | {_fmt_count(d.new_samples)} | {delta} | {tvd} | "
                     f"{'; '.join(schema) or 'unchanged'} |")
    lines += ["", f"Leakage findings: {result.leakage_base} → {result.leakage_new}", ""]
    for status, title in (("new", "New findings"), ("worsened", "Worsened"), ("resolved", "Resolved")):
        items = result.by_status(status)
        if not items:
            continue
        lines.append(f"### {title} ({len(items)})")
        lines += [f"- {_change_line(c)}" for c in items[:max_items]]
        if len(items) > max_items:
            lines.append(f"- … and {len(items) - max_items} more")
        lines.append("")
    unchanged = result.by_status("unchanged") + result.by_status("improved")
    if unchanged:
        lines += ["<details><summary>Unchanged or improved findings "
                  f"({len(unchanged)})</summary>", ""]
        lines += [f"- {_change_line(c)}" for c in unchanged[:max_items * 2]]
        lines += ["", "</details>", ""]
    return "\n".join(lines).rstrip() + "\n"


def to_json(result: DiffResult) -> dict[str, Any]:
    def ref(f: Finding | None) -> dict[str, Any] | None:
        if f is None:
            return None
        return {"finding_id": f.finding_id, "rule_code": f.rule_code, "severity": f.severity.value,
                "summary": f.summary, "affected_count": f.affected_count, "affected_ratio": f.affected_ratio}

    return {
        "passed": not result.failures,
        "failures": result.failures,
        "benign_growth": result.benign_growth,
        "bounded": result.bounded,
        "base": result.base_target,
        "new": result.new_target,
        "leakage": {"base": result.leakage_base, "new": result.leakage_new},
        "splits": [{"split": d.split, "base_samples": d.base_samples, "new_samples": d.new_samples,
                    "label_tvd": None if d.label_tvd is None else round(d.label_tvd, 4),
                    "added_columns": d.added_columns, "removed_columns": d.removed_columns,
                    "dtype_changes": {c: list(v) for c, v in d.dtype_changes.items()}} for d in result.splits],
        "findings": [{"status": c.status, "key": c.key, "base": ref(c.base), "new": ref(c.new)}
                     for c in result.changes],
    }
