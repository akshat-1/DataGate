"""Fill benchmarks/public_audits/TEMPLATE.md from an audit report (for opt-in audits of public datasets)."""

from __future__ import annotations

import re
from pathlib import Path

from datagate.core.models import AuditReport

_FIELD = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def fields(report: AuditReport, *, title: str | None = None, command: str = "") -> dict[str, str]:
    remote = report.remote
    ds = report.dataset
    splits = ", ".join(f"{s.name} {s.samples:,}" for s in (ds.splits if ds else [])) or "n/a"
    rows = ["| Severity | Rule | Summary | Affected | Basis |", "|---|---|---|---|---|"]
    rows += [f"| {f.severity.value} | `{f.rule_code}` | {_cell(f.summary)} | {f.affected_count} | "
             f"{f.confidence_basis.value} |" for f in report.findings]
    counts = ", ".join(f"{k} {v}" for k, v in report.counts_by_severity.items() if v) or "none"
    return {
        "title": title or (remote.source_url if remote else (ds.source if ds else "dataset")),
        "source": remote.source_url if remote else (ds.source if ds else ""),
        "provider": remote.provider if remote else "local",
        "coverage": remote.coverage_badge.value if remote else "Local full scan",
        "coverage_note": (remote.coverage_note if remote else "") or "",
        "bytes": f"{remote.bytes_transferred:,}" if remote else "n/a",
        "samples": f"{ds.total_samples:,}" if ds else "n/a",
        "splits": splits,
        "preset": report.preset,
        "tool_version": report.tool_version,
        "generated_at": report.generated_at,
        "counts": counts,
        "findings_table": "\n".join(rows) if report.findings else "No findings.",
        "command": command,
    }


def render(template: str, values: dict[str, str]) -> str:
    return _FIELD.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def render_file(report_path: Path, template_path: Path, *, title: str | None = None, command: str = "") -> str:
    report = AuditReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    return render(template_path.read_text(encoding="utf-8"), fields(report, title=title, command=command))
