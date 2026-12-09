"""`datagate view`: serve the local triage UI for a JSON report."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape

from datagate.cli.main import app
from datagate.core.errors import UsageError


@app.command("view")
def view(
    report: str = typer.Argument(..., help="A JSON report written by `datagate audit --out report.json`."),
    dataset: Optional[str] = typer.Option(None, "--dataset", help="Local dataset root to preview media from (default: the report's target if it is a local folder)."),  # noqa: UP045
    evidence: Optional[str] = typer.Option(None, "--evidence", help="Preview folder written by `audit --save-evidence` (default: ./evidence next to the report, if present)."),  # noqa: UP045
    port: int = typer.Option(0, "--port", help="Port on 127.0.0.1 (0 = pick a free one)."),
    out_dir: str = typer.Option("triage", "--out-dir", help="Where exported decisions are written."),
    open_browser: bool = typer.Option(False, "--open", help="Open the viewer in the default browser."),
) -> int:
    """Triage findings in a local browser UI: inspect duplicate pairs and label suspects, export decisions.

    Binds to 127.0.0.1 only and requires the per-session token printed below. Never writes to the dataset.
    """
    from datagate.viewer.server import load_report, make_server, serve_forever

    try:
        data = load_report(report)
    except (OSError, ValueError) as exc:
        raise UsageError(f"cannot read report {report}: {exc}") from exc
    root = dataset
    if root is None and Path(str(data.get("target", ""))).is_dir():
        root = str(data["target"])
    if root is not None and not Path(root).is_dir():
        raise UsageError(f"--dataset {root} is not a directory")
    if evidence is None and (Path(report).parent / "evidence" / "index.json").is_file():
        evidence = str(Path(report).parent / "evidence")
    if evidence is not None and not (Path(evidence) / "index.json").is_file():
        raise UsageError(f"--evidence {evidence} has no index.json (write it with `audit --save-evidence`)")
    if not 0 <= port <= 65535:
        raise UsageError("--port must be between 0 and 65535")
    try:
        server, _state, url = make_server(data, root, out_dir, port, evidence=evidence)
    except OSError as exc:
        raise UsageError(f"cannot listen on 127.0.0.1:{port}: {exc}") from exc
    console = Console()
    console.print(f"DataGate viewer on [bold]{escape(url)}[/]  (Ctrl-C to stop)", highlight=False)
    sources = [s for s in (root, evidence) if s]
    console.print(f"[dim]media from: {escape(', '.join(sources) or '<none: embedded thumbnails only>')} · "
                  f"exports to: {escape(out_dir)}[/]", highlight=False)
    if open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        serve_forever(server)
    except KeyboardInterrupt:
        console.print("[dim]viewer stopped[/]")
    return 0
