"""Standalone-executable launch helpers."""

from __future__ import annotations

import sys

import pytest

from datagate import _launch
from datagate.cli import main as cli_main


def test_not_double_click_outside_frozen_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert _launch.launched_by_double_click() is False


def test_module_command_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert _launch.module_command("datagate.profiler.instrument")[1:] == [_launch.RUN_MODULE_FLAG,
                                                                         "datagate.profiler.instrument"]


def test_dispatch_rejects_unknown_module() -> None:
    assert _launch.dispatch(["datagate", "audit"]) is False
    with pytest.raises(SystemExit):
        _launch.dispatch(["datagate", _launch.RUN_MODULE_FLAG, "os"])


def test_double_click_opens_the_ui(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from datagate.cli import ui_cmd

    monkeypatch.setattr(sys, "argv", ["datagate.exe"])
    monkeypatch.setattr(_launch, "launched_by_double_click", lambda: True)
    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(ui_cmd, "start_ui", lambda port=0, open_browser=True, console=None: calls.append((port, open_browser)) or 0)
    with pytest.raises(SystemExit) as exc:
        cli_main.run()
    assert exc.value.code == 0
    assert calls == [(0, True)]
    out = capsys.readouterr().out
    assert "web browser" in out and "datagate.exe demo" in out
