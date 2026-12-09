"""`datagate fix DATASET`: write exclude_ids.json, splits_manifest.csv and code_fixes.diff (nothing is modified)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape

from datagate.checks.code_static.engine import analyze_code
from datagate.cli.main import app
from datagate.config.loader import resolve_config
from datagate.core.errors import UsageError
from datagate.remediation.ci_diff import load_report
from datagate.remediation.code_patches import build_code_diff
from datagate.remediation.fixer import STRATEGIES, parse_ratios, plan_fix, write_outputs


@app.command("fix")
def fix(
    dataset: str = typer.Argument(..., help="Dataset path or URL (audited again to collect complete duplicate "
                                            "clusters and groups)."),
    out_dir: Path = typer.Option(Path("datagate-fixes"), "--out-dir", help="Where to write the fix files."),
    report: Optional[Path] = typer.Option(None, "--report", help="Report JSON whose findings drive --strategy auto and the code patches."),  # noqa: UP045
    strategy: str = typer.Option("auto", "--strategy", help="auto | group | time | dedup"),
    ratios: Optional[str] = typer.Option(None, "--ratios", help="Target split ratios, e.g. 0.8,0.1,0.1 (default: keep the current proportions)."),  # noqa: UP045
    keep: str = typer.Option("train", "--keep", help="Which copy of a cross-split duplicate to keep: train | eval."),
    embargo: float = typer.Option(0.0, "--embargo", help="time strategy: gap after each cutoff (days for dates, raw units for numeric times)."),
    code: Optional[Path] = typer.Option(None, "--code", help="Code root for code_fixes.diff (the same path given to audit --code)."),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config"),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset"),  # noqa: UP045
    seed: Optional[int] = typer.Option(None, "--seed"),  # noqa: UP045
    time_column: Optional[str] = typer.Option(None, "--time-column"),  # noqa: UP045
    group_column: Optional[str] = typer.Option(None, "--group-column"),  # noqa: UP045
    max_samples: Optional[int] = typer.Option(None, "--max-samples"),  # noqa: UP045
    full_stream: bool = typer.Option(False, "--full-stream"),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> None:
    """Propose fixes for leakage: exclusions, a leak-free re-split and code patches. Verify with
    `datagate audit DATASET --manifest OUT/splits_manifest.csv --exclude OUT/exclude_ids.json`."""
    console = Console()
    if strategy not in STRATEGIES:
        raise UsageError(f"unknown --strategy {strategy}", hint=", ".join(STRATEGIES))
    cfg = resolve_config(config, {
        "preset": preset, "seed": seed,
        "dataset": {"timestamp_column": time_column, "group_column": group_column},
        "remote": {"max_samples": max_samples, "mode": "full-stream" if full_stream else None},
    })
    given = None
    if report is not None:
        given = load_report(report)
        if given is None:
            raise UsageError(f"{report} is not a DataGate report JSON")
    plan, scanned = plan_fix(dataset, cfg, strategy=strategy, ratios=parse_ratios(ratios), keep=keep,
                             embargo=embargo, report=given)
    paths = write_outputs(plan, out_dir)
    code_note = ""
    if code is not None:
        findings = [f for f in (given or scanned).findings if f.category.value == "pipeline_code"]
        if not findings:
            findings = analyze_code([str(code)], target_columns=cfg.raw.code.target_columns or None,
                                    ignore_rules=cfg.raw.code.ignore_rules or None).findings
        diff, skipped = build_code_diff(findings, code)
        diff_path = out_dir / "code_fixes.diff"
        diff_path.write_text(diff, encoding="utf-8")
        paths["code"] = diff_path
        code_note = (f"{diff.count('+++ ')} file(s) patched in {escape(str(diff_path))}"
                     + (f"; {len(skipped)} finding(s) need a manual fix" if skipped else ""))
        for s in skipped:
            plan.notes.append(s)
    if quiet:
        return
    summary = plan.summary()
    console.print(f"[bold]datagate fix[/] ({plan.strategy}) for {escape(plan.source)}: "
                  f"{summary['moved']} moved, {summary['excluded']} excluded of {summary['samples']} samples")
    for reason, n in summary["excluded_by_reason"].items():
        console.print(f"  excluded {n}: {escape(reason)}")
    console.print("  split sizes: " + ", ".join(f"{k} {v}" for k, v in summary["split_sizes"].items()))
    for note in plan.notes:
        console.print(f"  [yellow]note:[/] {escape(note)}")
    if code_note:
        console.print("  " + code_note)
    console.print(f"wrote {escape(str(paths['manifest']))}, {escape(str(paths['exclude']))}")
    console.print(f"verify: datagate audit {escape(dataset)} --manifest {escape(str(paths['manifest']))} "
                  f"--exclude {escape(str(paths['exclude']))}")
    if "code" in paths:
        console.print(f"apply code patches after review: cd {escape(str(code))} && patch -p1 < "
                      f"{escape(str(paths['code'].resolve()))}")
