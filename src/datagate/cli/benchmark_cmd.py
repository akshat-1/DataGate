"""`datagate benchmark`: run the seeded offline scenarios and write scorecard.json / scorecard.md."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape

from datagate.bench.runner import Outcome, run_benchmark, score, select
from datagate.cli.main import app
from datagate.core.errors import UsageError


@app.command("benchmark")
def benchmark(
    out: Path = typer.Option(Path("datagate-benchmark"), "--out", help="Directory for scorecard.json, scorecard.md "
                                                                       "and per-scenario reports."),
    seed: int = typer.Option(0, "--seed", help="Seed for every generated dataset and sample."),
    only: Optional[list[str]] = typer.Option(None, "--only", help="Run only scenarios whose name (glob) or category matches; repeatable or comma-separated."),  # noqa: UP045
    jobs: int = typer.Option(1, "--jobs", "-j", help="Scenarios run in parallel (0 = CPU count). Timings are most "
                                                     "faithful with 1."),
    timeout: float = typer.Option(300.0, "--timeout", help="Seconds allowed per scenario."),
    keep_work: bool = typer.Option(False, "--keep-work", help="Keep each scenario's generated data in OUT/work."),
    list_only: bool = typer.Option(False, "--list", help="List the scenarios and exit."),
    fail_under: float = typer.Option(1.0, "--fail-under", help="Exit 1 when overall recall is below this."),
    max_benign_fp: float = typer.Option(0.0, "--max-benign-fp", help="Exit 1 when the benign false-positive rate "
                                                                     "is above this."),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
) -> int:
    """Score DataGate on seeded bugs and clean controls (all offline; each scenario in its own subprocess)."""
    console = Console()
    chosen = select(only)
    if not chosen:
        raise UsageError(f"no scenario matches {only}", hint="see `datagate benchmark --list`")
    if list_only:
        for sc in chosen:
            tag = "clean" if sc.benign else ", ".join(sorted(sc.expected))
            console.print(f"{sc.name:34} {sc.category:12} {escape(tag)}")
        return 0
    workers = jobs if jobs > 0 else (os.cpu_count() or 1)

    def progress(done: int, total: int, outcome: Outcome) -> None:
        if quiet:
            return
        rec = score(outcome)
        mark = "[green]pass[/]" if rec["passed"] else "[red]FAIL[/]"
        console.print(f"[{done:>3}/{total}] {mark} {outcome.scenario.name} ({outcome.wall_seconds:.1f} s)")

    card = run_benchmark(out, seed=seed, only=only, jobs=workers, timeout=timeout, keep_work=keep_work,
                         progress=progress)
    s = card["summary"]
    recall, fp = s["recall"], s["benign_false_positive_rate"]
    if not quiet:
        console.print(f"[bold]{s['passed']}/{s['scenarios']} scenarios passed[/] · recall "
                      f"{'n/a' if recall is None else f'{100 * recall:.1f}%'} · benign false positives "
                      f"{'n/a' if fp is None else f'{100 * fp:.1f}%'} · {card['perf']['total_seconds']} s")
        for name in s["failed"]:
            rec = next(r for r in card["scenarios"] if r["name"] == name)
            detail = "; ".join(x for x in (f"missed {rec['missed']}" if rec["missed"] else "",
                                           f"unexpected {rec['unexpected']}" if rec["unexpected"] else "",
                                           f"error {rec['error']}" if rec["error"] else "") if x)
            console.print(f"  [red]FAIL[/] {name}: {escape(detail)}")
        console.print(f"wrote {escape(str(out / 'scorecard.json'))} and {escape(str(out / 'scorecard.md'))}")
    bad = (recall is not None and recall < fail_under) or (fp is not None and fp > max_benign_fp)
    crashed = any(str(r["error"] or "").startswith("crash:") for r in card["scenarios"])
    return 1 if bad or crashed else 0
