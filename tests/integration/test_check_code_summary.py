"""check-code reports how many files it checked and skips virtualenvs of any name."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagate.cli.main import main


def test_check_code_counts_files_and_skips_venvs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "train.py").write_text("x = 1\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "data.py").write_text("y = 2\n")
    venv = tmp_path / ".venv311"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (venv / "bin" / "activate_this.py").write_text("z = 3\n")
    out = tmp_path / "r.json"
    assert main(["check-code", str(tmp_path), "--out", str(out)]) == 0
    assert "2 Python file(s) checked" in capsys.readouterr().out
    assert json.loads(out.read_text())["code_files_scanned"] == 2
