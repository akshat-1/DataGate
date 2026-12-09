"""`datagate cache info|clear`: inspect or empty the fingerprint cache."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from datagate.cli.main import app
from datagate.core.errors import UsageError
from datagate.remediation.fingerprint_cache import (
    DB_NAME,
    FingerprintCache,
    default_cache_dir,
    resolve_cache_dir,
)

cache_app = typer.Typer(help="Inspect or clear the fingerprint cache (see audit --cache-dir).", no_args_is_help=True)
app.add_typer(cache_app, name="cache")


def _dir(cache_dir: str | None) -> FingerprintCache:
    directory = resolve_cache_dir(cache_dir)
    if directory is None:
        raise UsageError("no cache directory: pass --cache-dir or set DATAGATE_CACHE_DIR",
                         hint=f"a conventional location is {default_cache_dir()}")
    if not (directory / DB_NAME).exists():
        raise UsageError(f"no fingerprint cache in {directory}")
    return FingerprintCache(directory)


@cache_app.command("info")
def info(cache_dir: Optional[str] = typer.Option(None, "--cache-dir")) -> None:  # noqa: UP045
    """Show what the cache holds (sources, reports, sample fingerprints, size)."""
    console = Console()
    with _dir(cache_dir) as cache:
        data = cache.info()
    console.print(f"[bold]{escape(data['path'])}[/]: {data['sources']} source(s), {data['reports']} report(s), "
                  f"{data['samples']} sample fingerprints, {data['size_bytes'] / 1e6:.1f} MB "
                  f"(cap {data['max_bytes'] / 1e6:.0f} MB)", soft_wrap=True, highlight=False)
    if data["entries"]:
        table = Table("source", "files", "last audit")
        for e in data["entries"]:
            when = datetime.fromtimestamp(e["last_scan"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            table.add_row(escape(e["source"]), str(e["files"]), when)
        console.print(table)


@cache_app.command("clear")
def clear(cache_dir: Optional[str] = typer.Option(None, "--cache-dir")) -> None:  # noqa: UP045
    """Delete every cached fingerprint and report (the next audit reads all data again)."""
    with _dir(cache_dir) as cache:
        cache.clear()
    Console().print("fingerprint cache cleared")
