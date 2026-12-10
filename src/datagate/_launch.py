"""Start DataGate helper modules in a child process, from a normal install or a standalone executable.

A pip install runs `python -m datagate.x`. A PyInstaller bundle has no `-m`: the executable re-invokes itself
with a private flag, and `dispatch()` (called first thing by the CLI entry point) runs the module instead.
"""

from __future__ import annotations

import runpy
import sys

RUN_MODULE_FLAG = "--datagate-run-module"
ALLOWED = ("datagate.checks.loader_probe.runner", "datagate.profiler.instrument", "datagate.bench.worker")


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def module_command(module: str) -> list[str]:
    if is_frozen():
        return [sys.executable, RUN_MODULE_FLAG, module]
    return [sys.executable, "-m", module]


def dispatch(argv: list[str]) -> bool:
    """Run a helper module when invoked as `<exe> --datagate-run-module MODULE ARGS...`; True if handled."""
    if len(argv) < 3 or argv[1] != RUN_MODULE_FLAG:
        return False
    module = argv[2]
    if module not in ALLOWED:
        raise SystemExit(f"unknown helper module {module!r}")
    sys.argv = [module, *argv[3:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return True


FROZEN_IMPORT_HINT = ("The standalone datagate executable can only import the packages it bundles (numpy, "
                      "pyarrow, Pillow...). To probe loaders that need torch or your own dependencies, install "
                      "DataGate with pip into your training environment.")


def launched_by_double_click() -> bool:
    """True when a Windows standalone executable was started from Explorer instead of a terminal.

    A double-clicked console program gets a new console shared only with its own processes (the
    PyInstaller bootloader and the Python child), so its window closes as soon as it exits.
    """
    if sys.platform != "win32" or not is_frozen():
        return False
    try:
        import ctypes

        buf = (ctypes.c_uint32 * 16)()
        count = int(ctypes.windll.kernel32.GetConsoleProcessList(buf, 16))  # type: ignore[attr-defined,unused-ignore]
    except Exception:
        return False
    return 0 < count <= 2


DOUBLE_CLICK_HELP = """
DataGate is a command-line tool, so double-clicking it only shows the help above.
To use it, open PowerShell or Command Prompt in this folder and run, for example:

    .\\datagate.exe demo                 # try it on bundled datasets with seeded bugs
    .\\datagate.exe audit C:\\path\\to\\dataset --out report.html
    .\\datagate.exe --help               # all commands

(Tip: in File Explorer, type "powershell" in the address bar of this folder and press Enter.)
"""
