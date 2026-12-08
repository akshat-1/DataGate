"""`datagate demo`: audit bundled synthetic datasets with seeded bugs."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from datagate.cli.main import app
from datagate.cli.output import show, write_outputs
from datagate.config.loader import resolve_config
from datagate.connectors.remote.budget import Staging
from datagate.core.engine import ProbeSpec, run_audit
from datagate.core.errors import EXIT_FINDINGS, EXIT_OK
from datagate.core.models import AuditReport
from datagate.demo.expected import EXPECTED, EXPECTED_SEMANTIC
from datagate.demo.generate import make_all
from datagate.demo.leakage import make_group

DEMO_REPO = Path(__file__).resolve().parents[1] / "demo" / "assets" / "buggy_repo"


def run_demo(out_dir: Path, *, console: Console | None, verbose: bool = False,
             semantic: bool = False) -> dict[str, AuditReport]:
    reports: dict[str, AuditReport] = {}
    with Staging() as staging:
        root = staging.open() / "fixtures"
        datasets = make_all(root)
        datasets["pipeline"] = make_group(root / "pipeline")
        if semantic:
            from datagate.demo.semantic import (
                make_blobs,
                make_crop_leak,
                make_paraphrase_leak,
                make_topic_shift,
            )

            datasets["semantic_text"] = make_paraphrase_leak(root / "semantic_text")
            datasets["semantic_images"] = make_crop_leak(root / "semantic_images")
            datasets["semantic_shift"] = make_topic_shift(root / "semantic_shift")
            datasets["label_noise"] = make_blobs(root / "label_noise")[0]
        for name, path in datasets.items():
            over: dict[str, object] = {"preset": "standard"}
            if name in EXPECTED_SEMANTIC:
                over["semantic"] = {"enabled": True, "encoder": "hashing", "label_noise": name == "label_noise"}
            cfg = resolve_config(None, over, cwd=path)
            if name == "pipeline":
                probe = ProbeSpec(target="datagate_demo_loaders:get_loaders", pythonpath=[str(DEMO_REPO)],
                                  batches=int(cfg.threshold("probe_batches")), timeout=60.0)
                report = run_audit(str(path), cfg, code_paths=[str(DEMO_REPO)], probe=probe)
            else:
                report = run_audit(str(path), cfg)
            display = f"demo/{name}"
            report = report.model_copy(update={
                "target": display,
                "dataset": report.dataset.model_copy(update={"source": display}),
            })
            reports[name] = report
            if console is not None:
                show(report, console, verbose)
            write_outputs(report, [("json", out_dir / f"demo-{name}.json"), ("html", out_dir / f"demo-{name}.html")],
                          console)
    return reports


@app.command()
def demo(
    out_dir: Path = typer.Option(Path("datagate-demo"), "--out-dir", help="Where to write the demo reports."),
    check: bool = typer.Option(False, "--check", help="Exit 1 unless every seeded bug is caught."),
    quiet: bool = typer.Option(False, "--quiet", "-q"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    semantic: bool = typer.Option(False, "--semantic", help="Also run the semantic demos (offline hashing encoder)."),
) -> int:
    """Run DataGate on bundled synthetic datasets and a buggy demo training repo with seeded bugs.

    The 'pipeline' demo also probes bundled numpy loaders in a subprocess (DataGate's own demo code).
    """
    console = Console()
    t0 = time.perf_counter()
    reports = run_demo(out_dir, console=None if quiet else console, verbose=verbose, semantic=semantic)
    expected = {**EXPECTED, **EXPECTED_SEMANTIC}
    elapsed = time.perf_counter() - t0
    table = Table(title=f"Demo summary ({elapsed:.1f}s)", title_justify="left", header_style="bold")
    for col in ("dataset", "findings", "seeded bugs caught", "missing"):
        table.add_column(col)
    all_ok = True
    for name, report in reports.items():
        found = {f.rule_code for f in report.findings}
        missing = sorted(expected[name] - found)
        all_ok = all_ok and not missing
        table.add_row(name, str(len(report.findings)),
                      f"{len(expected[name]) - len(missing)}/{len(expected[name])}", ", ".join(missing) or "—")
    console.print(table)
    console.print(f"[dim]reports written to {escape(str(out_dir))}/[/]", highlight=False)
    if check and not all_ok:
        console.print("[bold red]demo check failed: some seeded bugs were not caught[/]")
        return EXIT_FINDINGS
    return EXIT_OK
