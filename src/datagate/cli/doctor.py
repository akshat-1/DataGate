"""`datagate doctor`: environment, optional extras and credential *presence* checks (never values)."""

from __future__ import annotations

import importlib
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from datagate.cli.main import app
from datagate.connectors.remote.budget import stale_temp_dirs

CORE = ["typer", "rich", "pydantic", "yaml", "pyarrow", "numpy", "PIL", "xxhash", "httpx", "charset_normalizer",
        "jinja2"]
OPTIONAL = {"torch": "live DataLoader probe (Phase 3)", "torchvision": "transform-aware probe",
            "fastembed": "semantic checks (--semantic)", "sklearn": "semantic / label-noise checks",
            "fsspec": "cloud buckets (Phase 5)", "psutil": "loader profiler (Phase 6)"}


def _version(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
    except Exception:
        return None
    return str(getattr(m, "__version__", getattr(m, "VERSION", "installed")))


def collect_checks(network: bool = False) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    py_ok = sys.version_info >= (3, 10)
    rows.append(("python", "ok" if py_ok else "fail", sys.version.split()[0]))
    for mod in CORE:
        v = _version(mod)
        rows.append((mod, "ok" if v else "fail", v or "missing (reinstall datagate)"))
    for mod, purpose in OPTIONAL.items():
        v = _version(mod)
        rows.append((f"{mod} (optional)", "ok" if v else "info", f"{v} · {purpose}" if v else f"not installed · {purpose}"))

    from datagate.intelligence.encoders import default_model_cache

    cache = default_model_cache()
    models = sorted(p.name for p in cache.iterdir() if p.is_dir()) if cache.is_dir() else []
    rows.append(("semantic models", "ok" if models else "info",
                 f"{len(models)} cached in {cache}" if models else
                 f"none cached in {cache} (the first --semantic run downloads one)"))

    from datagate.connectors.remote.huggingface import hf_token

    rows.append(("HF token", "ok" if hf_token() else "info",
                 "found (value hidden)" if hf_token() else "not set (needed only for gated/private datasets)"))
    kaggle_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    kjson = kaggle_dir / "kaggle.json"
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        rows.append(("Kaggle credentials", "ok", "KAGGLE_USERNAME/KAGGLE_KEY set (values hidden)"))
    elif kjson.is_file():
        mode = stat.S_IMODE(kjson.stat().st_mode)
        rows.append(("Kaggle credentials", "ok" if mode & 0o077 == 0 else "warn",
                     f"{kjson} found" + ("" if mode & 0o077 == 0 else f" (permissions {oct(mode)}: run chmod 600)")))
    else:
        rows.append(("Kaggle credentials", "info", "not configured (needed for Kaggle links)"))
    rows.append(("GOOGLE_API_KEY", "ok" if os.environ.get("GOOGLE_API_KEY") else "info",
                 "set (value hidden)" if os.environ.get("GOOGLE_API_KEY") else "not set (optional, Drive folders)"))

    tmp = Path(tempfile.gettempdir())
    writable = os.access(tmp, os.W_OK)
    free_gb = shutil.disk_usage(tmp).free / 1e9
    rows.append(("temp dir", "ok" if writable and free_gb > 1 else "warn",
                 f"{tmp} · {'writable' if writable else 'NOT writable'} · {free_gb:.1f} GB free"))
    stale = stale_temp_dirs()
    rows.append(("stale temp dirs", "warn" if stale else "ok",
                 f"{len(stale)} left by crashed runs (datagate doctor --clean)" if stale else "none"))
    if network:
        import httpx

        from datagate.connectors.remote.huggingface import hf_endpoint

        try:
            r = httpx.head(hf_endpoint(), timeout=10)
            rows.append(("network", "ok", f"{hf_endpoint()} → HTTP {r.status_code}"))
        except httpx.HTTPError as exc:
            rows.append(("network", "warn", f"cannot reach {hf_endpoint()}: {type(exc).__name__}"))
    return rows


@app.command()
def doctor(
    clean: bool = typer.Option(False, "--clean", help="Remove stale temp dirs left by crashed runs."),
    network: bool = typer.Option(False, "--network", help="Also test connectivity to the Hugging Face Hub."),
) -> int:
    """Check the installation, optional extras and environment health."""
    console = Console()
    if clean:
        for p in stale_temp_dirs():
            shutil.rmtree(p, ignore_errors=True)
            console.print(f"[dim]removed {escape(str(p))}[/]", highlight=False)
    rows = collect_checks(network)
    table = Table(title="DataGate doctor", title_justify="left", header_style="bold")
    table.add_column("check")
    table.add_column("status")
    table.add_column("detail")
    style = {"ok": "green", "warn": "yellow", "fail": "bold red", "info": "cyan"}
    for name, status, detail in rows:
        table.add_row(name, f"[{style[status]}]{status}[/]", detail)
    console.print(table)
    failed = any(s == "fail" for _, s, _ in rows)
    console.print("[bold red]core checks failed[/]" if failed else "[green]core installation healthy[/]")
    return 1 if failed else 0
