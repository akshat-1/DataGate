"""`datagate check-code` (static pipeline linter) and `datagate probe` (live DataLoader probe)."""

from __future__ import annotations

import time
from typing import Any, Optional

import typer
from rich.console import Console

from datagate.cli.audit import _csv_list, make_probe_spec
from datagate.cli.main import app
from datagate.cli.output import plan_outputs, show, write_outputs
from datagate.config.loader import resolve_config
from datagate.core.engine import code_only_report, run_code_checks
from datagate.core.errors import UsageError


def _finish(report: Any, out: list[str] | None, fmt: list[str] | None, formats: list[str], quiet: bool,
            verbose: bool) -> int:
    planned = plan_outputs(list(out or []), _csv_list(fmt) or formats)
    console = Console()
    if not quiet:
        show(report, console, verbose)
    write_outputs(report, planned, None if quiet else console)
    return int(report.exit_code)


@app.command("check-code")
def check_code(
    paths: list[str] = typer.Argument(..., help="Files or directories with training code."),
    target_column: Optional[list[str]] = typer.Option(None, "--target-column", help="Target column name(s)."),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset"),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config"),  # noqa: UP045
    fail_on: Optional[str] = typer.Option(None, "--fail-on"),  # noqa: UP045
    out: Optional[list[str]] = typer.Option(None, "--out", help="Report file(s): .html/.json/.sarif."),  # noqa: UP045
    fmt: Optional[list[str]] = typer.Option(None, "--format"),  # noqa: UP045
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> int:
    """Statically lint ML training code for leakage and train/eval pipeline bugs (never runs it)."""
    started = time.perf_counter()
    cfg = resolve_config(config, {"preset": preset, "fail_on": fail_on,
                                  "code": {"target_columns": _csv_list(target_column) or None}})
    if not cfg.enabled("code_static"):
        raise UsageError("the code_static check group is disabled by the selected preset/config")
    findings, analysis = run_code_checks(cfg, paths, None)
    if analysis is not None and not analysis.files:
        raise UsageError(f"no Python files found under {', '.join(paths)}")
    report = code_only_report(", ".join(paths), findings, cfg, started,
                              code_files=len(analysis.files) if analysis is not None else None)
    return _finish(report, out, fmt, list(cfg.raw.report.formats), quiet, verbose)


def _parse_sweep(value: str | None) -> list[int]:
    if not value:
        return []
    try:
        out = sorted({int(v) for v in value.split(",") if v.strip()})
    except ValueError as exc:
        raise UsageError(f"--sweep-workers expects comma-separated integers, got {value!r}") from exc
    if any(v < 0 or v > 64 for v in out):
        raise UsageError("--sweep-workers values must be between 0 and 64")
    return out


@app.command("probe")
def probe_cmd(
    target: str = typer.Argument(..., help="module:function returning DataLoaders (dict, tuple or one loader)."),
    pythonpath: Optional[list[str]] = typer.Option(None, "--pythonpath", help="Extra import path (repeatable)."),  # noqa: UP045
    kwargs: Optional[str] = typer.Option(None, "--kwargs", help="JSON keyword arguments for the function."),  # noqa: UP045
    batches: Optional[int] = typer.Option(None, "--batches", help="Batches per loader (default: preset)."),  # noqa: UP045
    timeout: float = typer.Option(120.0, "--timeout", help="Seconds before the probe is stopped."),
    allow_gpu: bool = typer.Option(False, "--allow-gpu", help="Let the probe see GPUs (default: CPU only)."),
    code: Optional[list[str]] = typer.Option(None, "--code", help="Also lint this code (links findings)."),  # noqa: UP045
    profile: bool = typer.Option(False, "--profile", help="Also profile loader performance (timing, workers, memory)."),
    profile_batches: int = typer.Option(30, "--profile-batches", help="Batches timed per loader with --profile."),
    step_ms: float = typer.Option(0.0, "--step-ms", help="Simulated training-step time per batch (ms) for stall analysis."),
    sweep_workers: Optional[str] = typer.Option(None, "--sweep-workers", help="Worker counts to measure, e.g. 0,2,4,8."),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset"),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config"),  # noqa: UP045
    fail_on: Optional[str] = typer.Option(None, "--fail-on"),  # noqa: UP045
    out: Optional[list[str]] = typer.Option(None, "--out"),  # noqa: UP045
    fmt: Optional[list[str]] = typer.Option(None, "--format"),  # noqa: UP045
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> int:
    """Run your DataLoaders for a few batches in a subprocess and check real tensors.

    WARNING: this imports and executes your code (CPU only unless --allow-gpu).
    """
    from datagate.reporting.correlate import correlate

    started = time.perf_counter()
    cfg = resolve_config(config, {"preset": preset, "fail_on": fail_on})
    if not cfg.enabled("probe"):
        raise UsageError("the probe check group is disabled by the selected preset/config")
    spec = make_probe_spec(target, pythonpath, kwargs, batches, timeout, allow_gpu, int(cfg.threshold("probe_batches")))
    sweep = _parse_sweep(sweep_workers)
    if (sweep or step_ms) and not profile:
        raise UsageError("--sweep-workers/--step-ms need --profile")
    if profile_batches < 2:
        raise UsageError("--profile-batches must be >= 2")
    findings, analysis = run_code_checks(cfg, _csv_list(code) or None, spec)
    if profile and spec is not None:
        from datagate.profiler.runner import run_profile

        prof = run_profile(spec.target, batches=profile_batches, pythonpath=spec.pythonpath, kwargs=spec.kwargs,
                           timeout=max(timeout, 60.0) * (1 + len(sweep)), allow_gpu=allow_gpu, step_ms=step_ms,
                           sweep=sweep)
        findings += prof.findings
    report = code_only_report(target, correlate(findings, analysis), cfg, started,
                              code_files=len(analysis.files) if analysis is not None else None)
    return _finish(report, out, fmt, list(cfg.raw.report.formats), quiet, verbose)
