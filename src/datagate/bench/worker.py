"""Run one benchmark scenario in this process: `python -m datagate.bench.worker NAME WORKDIR SEED`.

Builds the scenario's data under WORKDIR/data, runs it, and writes WORKDIR/result.json (rule codes found with their
worst severity, typed error, samples scanned, timings, peak RSS) plus WORKDIR/report.json when a report exists.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from datagate.bench.scenarios import BuildContext, Run, get_scenario

SEVERITY_RANK = {"INFO": 0, "WARN": 1, "HIGH": 2, "CRITICAL": 3}


def peak_rss_mb() -> tuple[float | None, float | None]:
    """(this process, its waited-for children) peak resident set size in MiB; None where unsupported."""
    try:
        import resource
    except ImportError:  # Windows: psutil's peak working set, when installed
        try:
            import psutil

            return round(psutil.Process().memory_info().peak_wset / (1024 * 1024), 1), None
        except Exception:
            return None, None
    scale = 1 / (1024 * 1024) if sys.platform == "darwin" else 1 / 1024  # bytes on macOS, KiB on Linux
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    return round(own, 1), round(children, 1) if children else None


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def execute(run: Run, seed: int, cwd: Path) -> Any:
    from datagate.config.loader import resolve_config
    from datagate.core.engine import ProbeSpec, code_only_report, run_audit, run_code_checks
    from datagate.reporting.correlate import correlate

    cfg = resolve_config(None, _merge({"seed": seed, "cache": {"enabled": False}}, run.config), cwd=cwd)
    started = time.perf_counter()
    if run.kind == "audit":
        return run_audit(run.target, cfg)
    if run.kind == "code":
        findings, analysis = run_code_checks(cfg, [run.target], None)
    elif run.kind == "probe":
        spec = ProbeSpec(target=run.target, pythonpath=list(run.pythonpath),
                         batches=int(cfg.threshold("probe_batches")), timeout=180.0)
        findings, analysis = run_code_checks(cfg, None, spec)
    else:
        raise ValueError(f"unknown run kind {run.kind!r}")
    return code_only_report(run.target, correlate(findings, analysis), cfg, started)


def run_scenario(name: str, workdir: Path, seed: int) -> dict[str, Any]:
    from datagate.core.errors import DataGateError

    scenario = get_scenario(name)
    ctx = BuildContext(workdir / "data", seed)
    ctx.root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"name": name, "found": {}, "error": None, "samples": 0, "diagnostics": None}
    t0 = time.perf_counter()
    try:
        run = scenario.build(ctx)
        result["generate_seconds"] = round(time.perf_counter() - t0, 3)
        os.environ.update(ctx.env)
        t1 = time.perf_counter()
        try:
            report = execute(run, seed, workdir)
        except DataGateError as exc:
            result["error"] = type(exc).__name__
            result["diagnostics"] = f"{exc} | hint: {getattr(exc, 'hint', '') or ''}".strip()
        else:
            for f in report.findings:
                sev = f.severity.value
                if SEVERITY_RANK[sev] >= SEVERITY_RANK.get(result["found"].get(f.rule_code, "INFO"), 0):
                    result["found"][f.rule_code] = sev
            if report.dataset is not None:
                result["samples"] = int(report.dataset.total_samples)
            (workdir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        result["audit_seconds"] = round(time.perf_counter() - t1, 3)
    except Exception as exc:
        result["error"] = f"crash:{type(exc).__name__}"
        result["diagnostics"] = traceback.format_exc(limit=8)
    finally:
        ctx.close()
    result["peak_rss_mb"], result["children_peak_rss_mb"] = peak_rss_mb()
    return result


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("usage: python -m datagate.bench.worker NAME WORKDIR SEED", file=sys.stderr)
        return 2
    workdir = Path(args[1])
    result = run_scenario(args[0], workdir, int(args[2]))
    (workdir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
