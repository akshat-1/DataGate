"""`datagate` command-line entry point with documented exit codes."""

from __future__ import annotations

import logging
import sys
import traceback

import typer
from rich.console import Console
from rich.markup import escape

from datagate import __version__

try:  # typer >= 0.20 vendors click as typer._click; older releases use click itself
    from typer._click import exceptions as _cx
except ImportError:  # pragma: no cover
    from click import exceptions as _cx  # type: ignore[no-redef]
from datagate.connectors.remote.budget import install_signal_cleanup
from datagate.core.errors import EXIT_INTERNAL, EXIT_INTERRUPTED, EXIT_USAGE, DataGateError
from datagate.core.scrub import install_log_scrubbing, scrub_text

app = typer.Typer(
    name="datagate",
    help="Pre-flight auditor for ML datasets, remote dataset links and data pipelines.\n\n"
         "Exit codes: 0 pass · 1 findings at/above --fail-on · 2 usage/config error · "
         "3 remote access error · 4 internal error · 130 interrupted.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)
STATE = {"debug": False}
err = Console(stderr=True)


def _version(value: bool) -> None:
    if value:
        print(f"datagate {__version__}")
        raise typer.Exit(0)


@app.callback()
def _root(
    debug: bool = typer.Option(False, "--debug", help="Show tracebacks and debug logs."),
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show version."),
) -> None:
    STATE["debug"] = debug
    logging.basicConfig(level=logging.DEBUG if debug else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


from datagate.cli import audit as _audit  # noqa: E402,F401  (registers commands)
from datagate.cli import benchmark_cmd as _benchmark_cmd  # noqa: E402,F401
from datagate.cli import cache_cmd as _cache_cmd  # noqa: E402,F401
from datagate.cli import ci_diff_cmd as _ci_diff_cmd  # noqa: E402,F401
from datagate.cli import code_cmds as _code_cmds  # noqa: E402,F401
from datagate.cli import demo as _demo  # noqa: E402,F401
from datagate.cli import doctor as _doctor  # noqa: E402,F401
from datagate.cli import fix_cmd as _fix_cmd  # noqa: E402,F401
from datagate.cli import ui_cmd as _ui_cmd  # noqa: E402,F401
from datagate.cli import view_cmd as _view_cmd  # noqa: E402,F401


def main(argv: list[str] | None = None) -> int:
    install_log_scrubbing()
    install_signal_cleanup()
    try:
        rv = app(args=argv, standalone_mode=False, prog_name="datagate")
        return rv if isinstance(rv, int) else 0
    except typer.Exit as exc:
        return exc.exit_code
    except typer.Abort:
        err.print("aborted")
        return EXIT_INTERRUPTED
    except _cx.ClickException as exc:
        exc.show()
        return EXIT_USAGE
    except DataGateError as exc:
        err.print(f"[bold red]error:[/] {escape(scrub_text(exc.message))}", highlight=False)
        if exc.hint:
            err.print(f"  [green]→[/] {escape(scrub_text(exc.hint))}", highlight=False)
        if STATE["debug"]:
            err.print(escape(scrub_text(traceback.format_exc())), highlight=False)
        return exc.exit_code
    except KeyboardInterrupt:
        err.print("\ninterrupted; temporary files were removed")
        return EXIT_INTERRUPTED
    except Exception as exc:  # pragma: no cover - last-resort guard
        err.print(f"[bold red]internal error:[/] {type(exc).__name__}: {escape(scrub_text(str(exc)))}", highlight=False)
        if STATE["debug"]:
            err.print(escape(scrub_text(traceback.format_exc())), highlight=False)
        else:
            err.print("  re-run with --debug for a traceback")
        return EXIT_INTERNAL


def run() -> None:
    from datagate._launch import DOUBLE_CLICK_HELP, dispatch, launched_by_double_click

    if dispatch(sys.argv):  # helper subprocess of a standalone executable
        return
    if len(sys.argv) == 1 and launched_by_double_click():
        print(DOUBLE_CLICK_HELP)
        rv = main(["ui"])  # opens the browser app; the console window stays open while it runs
        if rv:
            try:
                input("Press Enter to close this window...")
            except (EOFError, KeyboardInterrupt):
                pass
        sys.exit(rv)
    sys.exit(main())


if __name__ == "__main__":
    run()
