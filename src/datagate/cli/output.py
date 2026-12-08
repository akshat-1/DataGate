"""Shared report-writing helpers for CLI commands."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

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
            console.print(f"[dim]wrote {fmt} report → {path}[/]", highlight=False)


def show(report: AuditReport, console: Console, verbose: bool) -> None:
    terminal.render(report, console, verbose=verbose)
