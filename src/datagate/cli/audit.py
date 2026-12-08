"""`datagate audit`: audit a local dataset or remote dataset link."""

from __future__ import annotations

from typing import Any, Optional

import typer
from rich.console import Console

from datagate.cli.main import app
from datagate.cli.output import plan_outputs, show, write_outputs
from datagate.config.loader import resolve_config
from datagate.core.engine import run_audit
from datagate.core.errors import UsageError


def _csv_list(values: Optional[list[str]]) -> list[str]:  # noqa: UP045
    out: list[str] = []
    for v in values or []:
        out.extend(p.strip() for p in v.split(",") if p.strip())
    return out


@app.command()
def audit(
    target: str = typer.Argument(..., help="Local path, or a dataset URL (hf://, huggingface.co, http(s)://...)."),
    splits: Optional[str] = typer.Option(None, "--splits", help="Comma-separated splits to audit, e.g. train,val,test."),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset", help="quick | standard | strict."),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config", help="Path to a .datagate.yaml (default: ./.datagate.yaml)."),  # noqa: UP045
    out: Optional[list[str]] = typer.Option(None, "--out", help="Write a report; format from extension (.html/.json/.sarif). Repeatable."),  # noqa: UP045
    fmt: Optional[list[str]] = typer.Option(None, "--format", help="terminal | json | sarif | html. Repeatable."),  # noqa: UP045
    remote_mode: Optional[str] = typer.Option(None, "--remote-mode", help="bounded | full-stream | inspect-only."),  # noqa: UP045
    inspect_only: bool = typer.Option(False, "--inspect-only", help="Show the remote manifest and scan plan; read no samples."),
    full_stream: bool = typer.Option(False, "--full-stream", help="Lift sample/byte caps (archive and row guards stay on)."),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", help="Sample cap (remote default 20000; local: unlimited)."),  # noqa: UP045
    max_download_mb: Optional[float] = typer.Option(None, "--max-download-mb", help="Remote byte cap in MB (default 500)."),  # noqa: UP045
    remote_files: Optional[list[str]] = typer.Option(None, "--remote-files", help="Glob(s) selecting remote files, e.g. '*.parquet'."),  # noqa: UP045
    label_column: Optional[str] = typer.Option(None, "--label-column"),  # noqa: UP045
    text_column: Optional[str] = typer.Option(None, "--text-column"),  # noqa: UP045
    image_column: Optional[str] = typer.Option(None, "--image-column"),  # noqa: UP045
    split_column: Optional[str] = typer.Option(None, "--split-column"),  # noqa: UP045
    id_column: Optional[str] = typer.Option(None, "--id-column"),  # noqa: UP045
    group_column: Optional[str] = typer.Option(None, "--group-column"),  # noqa: UP045
    time_column: Optional[str] = typer.Option(None, "--time-column"),  # noqa: UP045
    fail_on: Optional[str] = typer.Option(None, "--fail-on", help="INFO | WARN | HIGH | CRITICAL."),  # noqa: UP045
    seed: Optional[int] = typer.Option(None, "--seed"),  # noqa: UP045
    workers: Optional[int] = typer.Option(None, "--workers", help="Threads for image decoding."),  # noqa: UP045
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show every finding with evidence."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No terminal report (files are still written)."),
) -> int:
    """Audit a dataset for integrity problems (leakage and pipeline checks arrive in later phases)."""
    if inspect_only and full_stream:
        raise UsageError("--inspect-only and --full-stream are mutually exclusive")
    mode = remote_mode
    if inspect_only:
        mode = "inspect-only"
    elif full_stream:
        mode = "full-stream"
    overrides: dict[str, Any] = {
        "preset": preset, "fail_on": fail_on, "seed": seed, "workers": workers,
        "dataset": {"label_column": label_column, "text_column": text_column, "image_column": image_column,
                    "split_column": split_column, "id_column": id_column, "group_column": group_column,
                    "timestamp_column": time_column},
        "remote": {"mode": mode, "max_samples": max_samples, "max_download_mb": max_download_mb,
                   "files": _csv_list(remote_files) or None},
    }
    cfg = resolve_config(config, overrides)
    formats = _csv_list(fmt) or list(cfg.raw.report.formats)
    planned = plan_outputs(list(out or []), formats)
    report = run_audit(target, cfg, split_filter=_csv_list([splits]) if splits else None)
    console = Console()
    if not quiet:
        show(report, console, verbose)
    write_outputs(report, planned, None if quiet else console)
    return report.exit_code
