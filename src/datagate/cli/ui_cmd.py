"""`datagate ui`: run audits from a local browser app."""

from __future__ import annotations

import threading
import webbrowser

import typer
from rich.console import Console
from rich.markup import escape

from datagate.cli.main import app
from datagate.core.errors import UsageError


def start_ui(port: int = 0, open_browser: bool = True, console: Console | None = None) -> int:
    from datagate.webui.server import make_server, serve_forever

    if not 0 <= port <= 65535:
        raise UsageError("--port must be between 0 and 65535")
    try:
        server, _state, url = make_server(port)
    except OSError as exc:
        raise UsageError(f"cannot listen on 127.0.0.1:{port}: {exc}") from exc
    console = console or Console()
    console.print(f"DataGate UI running at [bold]{escape(url)}[/]", highlight=False)
    console.print("[dim]Open that link in your browser. Press Ctrl-C (or close this window) to stop.[/]")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        serve_forever(server)
    except KeyboardInterrupt:
        console.print("[dim]DataGate UI stopped[/]")
    return 0


@app.command("ui")
def ui(
    port: int = typer.Option(0, "--port", help="Port on 127.0.0.1 (0 = pick a free one)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Print the link instead of opening a browser."),
) -> int:
    """Open the DataGate app in your browser: pick a folder, paste a link, or check code, and read the results.

    Runs locally on 127.0.0.1 with a per-session token; your data never leaves this computer
    (except what remote links download).
    """
    return start_ui(port, not no_browser)
