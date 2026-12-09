"""Build the standalone `datagate` executable with PyInstaller (same command on Linux, macOS, Windows).

Usage: python packaging/build_exe.py [--dist DIR]   (needs `pip install . pyinstaller`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "datagate"
# heavy optional stacks are not bundled: probe/semantic users install DataGate with pip instead
EXCLUDE = ["torch", "torchvision", "sklearn", "fastembed", "onnxruntime", "matplotlib", "tkinter", "pytest",
           "IPython", "s3fs", "gcsfs", "adlfs"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default=str(ROOT / "dist-exe"))
    ap.add_argument("--work", default=str(ROOT / "build-exe"))
    args = ap.parse_args()
    sep = os.pathsep
    opts = [
        str(ROOT / "packaging" / "datagate_entry.py"),
        "--noconfirm", "--clean", "--onefile", "--name", "datagate", "--log-level", "WARN",
        "--distpath", args.dist, "--workpath", args.work, "--specpath", args.work,
        "--collect-data", "datagate", "--collect-submodules", "datagate",
        # data collection skips .py files; the demo copies this sample repo out as source
        "--add-data", f"{PKG / 'demo' / 'assets'}{sep}datagate/demo/assets",
    ]
    for mod in EXCLUDE:
        opts += ["--exclude-module", mod]
    PyInstaller.__main__.run(opts)


if __name__ == "__main__":
    main()
