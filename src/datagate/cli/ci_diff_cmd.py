"""`datagate ci-diff BASE NEW`: gate a dataset change in CI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape

from datagate.cli.main import app
from datagate.config.loader import resolve_config
from datagate.core.engine import run_audit
from datagate.core.models import AuditReport
from datagate.remediation.ci_diff import DEFAULT_FAIL_ON, diff_reports, load_report, to_json, to_markdown


def _report_for(arg: str, cfg: Any, console: Console | None) -> AuditReport:
    path = Path(arg)
    if path.is_file() and path.suffix.lower() == ".json":
        loaded = load_report(path)
        if loaded is not None:
            return loaded
    if console is not None:
        console.print(f"[dim]auditing {escape(arg)} …[/]")
    return run_audit(arg, cfg)


@app.command("ci-diff")
def ci_diff(
    base: str = typer.Argument(..., help="Baseline: a DataGate report JSON, or a dataset path/URL to audit."),
    new: str = typer.Argument(..., help="Candidate: a report JSON, or a dataset path/URL to audit the same way."),
    fail_on: str = typer.Option(DEFAULT_FAIL_ON, "--fail-on",
                                help="Comma list: new:<SEVERITY> (new or worsened findings), schema-change, "
                                     "balance-shift[:TVD], leakage-increase, drift, none."),
    markdown: Optional[Path] = typer.Option(None, "--markdown", help="Write a PR-comment Markdown summary."),  # noqa: UP045
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write the diff as JSON."),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config", help="Config used when auditing datasets."),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset"),  # noqa: UP045
    seed: Optional[int] = typer.Option(None, "--seed"),  # noqa: UP045
    max_samples: Optional[int] = typer.Option(None, "--max-samples"),  # noqa: UP045
    max_download_mb: Optional[float] = typer.Option(None, "--max-download-mb"),  # noqa: UP045
    full_stream: bool = typer.Option(False, "--full-stream"),
    cache_dir: Optional[str] = typer.Option(None, "--cache-dir", help="Fingerprint cache shared by both audits."),  # noqa: UP045
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Only print the verdict."),
) -> None:
    """Compare two audits: new / worsened / resolved findings, split sizes, label balance and schema."""
    console = Console()
    cfg = resolve_config(config, {
        "preset": preset, "seed": seed,
        "remote": {"max_samples": max_samples, "max_download_mb": max_download_mb,
                   "mode": "full-stream" if full_stream else None},
        "cache": {"dir": cache_dir},
    })
    base_report = _report_for(base, cfg, None if quiet else console)
    new_report = _report_for(new, cfg, None if quiet else console)
    result = diff_reports(base_report, new_report, fail_on)
    text = to_markdown(result)
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(text, encoding="utf-8")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(to_json(result), indent=2), encoding="utf-8")
    if quiet:
        console.print("ci-diff: " + ("FAILED — " + "; ".join(result.failures) if result.failures else "passed"),
                      markup=False)
    else:
        console.print(Markdown(text))
    raise typer.Exit(result.exit_code)
