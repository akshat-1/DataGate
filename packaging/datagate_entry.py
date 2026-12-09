"""Entry point for the standalone (PyInstaller) datagate executable."""

import multiprocessing

from datagate.cli.main import run

if __name__ == "__main__":
    multiprocessing.freeze_support()
    run()
