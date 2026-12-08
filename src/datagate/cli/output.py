"""Shared report-writing helpers for CLI commands."""

from __future__ import annotations

import csv
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from datagate.core.errors import UsageError
from datagate.core.models import AuditReport
from datagate.reporting import terminal
from datagate.reporting.html import write_html
from datagate.reporting.json_out import write_json
from datagate.reporting.sarif import write_sarif

_EXT = {".json": "json", ".sarif": "sarif", ".html": "html", ".htm": "html"}
_DEFAULT_NAME = {"json": "datagate-report.json", "sarif": "datagate-report.sarif", "html": "datagate-report.html"}


def plan_outputs(outs: list[str], formats: list[str]) -> list[tuple[str, Path]]:
    planned: list[tuple[str, Path]] = []
    for out in outs:
        p = Path(out)
        fmt = _EXT.get(p.suffix.lower())
        if fmt is None:
            raise UsageError(f"cannot infer report format from '{out}'", hint="use a .html, .json or .sarif extension")
        planned.append((fmt, p))
    for fmt in formats:
        if fmt == "terminal":
            continue
        if fmt not in _DEFAULT_NAME:
            raise UsageError(f"unknown format '{fmt}'", hint="choose terminal, json, sarif or html")
        if not any(f == fmt for f, _ in planned):
            planned.append((fmt, Path(_DEFAULT_NAME[fmt])))
    return planned


def write_outputs(report: AuditReport, planned: list[tuple[str, Path]], console: Console | None = None) -> None:
    for fmt, path in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        {"json": write_json, "sarif": write_sarif, "html": write_html}[fmt](report, path)
        if console is not None:
            console.print(f"[dim]wrote {fmt} report → {escape(str(path))}[/]", highlight=False)


def show(report: AuditReport, console: Console, verbose: bool) -> None:
    terminal.render(report, console, verbose=verbose)


def write_label_suspects(report: AuditReport, planned: list[tuple[str, Path]], console: Console | None = None) -> Path | None:
    """Write the ranked SUSPECTED_LABEL_ERROR list as CSV next to the first report file (if any)."""
    finding = next((f for f in report.findings if f.rule_code == "SUSPECTED_LABEL_ERROR"), None)
    if finding is None or not planned:
        return None
    rows = finding.details.get("suspects") or []
    path = planned[0][1].parent / "label_suspects.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["rank", "sample_id", "split", "given", "suggested", "p_given", "p_suggested", "margin"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, r in enumerate(rows, 1):
            w.writerow([i, *(r.get(c) for c in cols[1:])])
    if console is not None:
        console.print(f"[dim]wrote label suspects → {escape(str(path))}[/]", highlight=False)
    return path
