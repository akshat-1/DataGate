"""Single-file, fully offline HTML report (no external assets, strict CSP, autoescaped)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from datagate.core.models import AuditReport, Severity
from datagate.core.rules import RULES

_env = Environment(loader=PackageLoader("datagate.reporting", "templates"),
                   autoescape=select_autoescape(["html", "j2"]), trim_blocks=True, lstrip_blocks=True)


def _fmt_size(n: int | None) -> str:
    if n is None:
        return "?"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return str(n)


_env.filters["size"] = _fmt_size


def _label_bars(report: AuditReport, top: int = 12) -> list[dict[str, Any]]:
    out = []
    for s in report.dataset.splits:
        items = sorted(s.label_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        peak = max((v for _, v in items), default=1)
        out.append({"split": s.name, "total": s.samples, "more": max(0, len(s.label_counts) - top),
                    "bars": [{"label": k, "count": v, "pct": 100.0 * v / peak} for k, v in items]})
    return out


HTML_LIST_CAP = 10


def _trim(value: Any) -> Any:
    """Shorten long lists in finding details for the HTML view (JSON/CSV outputs keep everything)."""
    if isinstance(value, dict):
        return {k: _trim(v) for k, v in value.items()}
    if isinstance(value, list) and len(value) > HTML_LIST_CAP:
        return [_trim(v) for v in value[:HTML_LIST_CAP]] + [f"... {len(value) - HTML_LIST_CAP} more in the JSON report"]
    return value


def render_html(report: AuditReport) -> str:
    template = _env.get_template("report.html.j2")
    return template.render(
        r=report,
        severities=[s.value for s in (Severity.CRITICAL, Severity.HIGH, Severity.WARN, Severity.INFO)],
        categories=sorted({f.category.value for f in report.findings}),
        rules=RULES,
        label_bars=_label_bars(report),
        details_json=lambda d: json.dumps(_trim(d), indent=2, sort_keys=True, default=str),
    )


def write_html(report: AuditReport, path: Path) -> None:
    path.write_text(render_html(report), encoding="utf-8")
