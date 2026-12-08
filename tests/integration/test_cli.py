import json

import pytest

from datagate.cli.main import main
from datagate.demo.generate import make_tabular


@pytest.fixture
def tab(tmp_path):
    return make_tabular(tmp_path / "tab")


def test_audit_writes_all_formats(tab, tmp_path):
    out = tmp_path / "out"
    code = main(["audit", str(tab), "-q", "--out", str(out / "r.json"), "--out", str(out / "r.sarif"),
                 "--out", str(out / "r.html")])
    assert code == 0
    assert json.loads((out / "r.json").read_text())["schema_version"] == "1.0"
    assert json.loads((out / "r.sarif").read_text())["version"] == "2.1.0"
    assert (out / "r.html").read_text().startswith("<!DOCTYPE html>")


def test_strict_preset_fails_on_high(tab):
    assert main(["audit", str(tab), "-q", "--preset", "strict"]) == 1
    assert main(["audit", str(tab), "-q", "--fail-on", "WARN"]) == 1
    assert main(["audit", str(tab), "-q"]) == 0


@pytest.mark.parametrize("args", [
    ["audit", "/definitely/not/here"],
    ["audit", "s3://bucket/key"],
    ["audit", ".", "--preset", "nope"],
    ["audit", ".", "--out", "report.txt"],
    ["audit", ".", "--inspect-only", "--full-stream"],
    ["audit"],
    ["no-such-command"],
])
def test_usage_errors_exit_2(args, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(args) == 2


def test_kaggle_without_credentials_exits_3(capsys):
    assert main(["audit", "https://www.kaggle.com/datasets/a/b"]) == 3
    assert "kaggle.json" in capsys.readouterr().err


def test_doctor_and_version(capsys):
    assert main(["doctor"]) == 0
    assert "core installation healthy" in capsys.readouterr().out
    assert main(["--version"]) == 0


def test_config_file_is_used(tab, tmp_path, monkeypatch):
    (tmp_path / ".datagate.yaml").write_text("preset: strict\n")
    monkeypatch.chdir(tmp_path)
    assert main(["audit", str(tab), "-q"]) == 1
    (tmp_path / ".datagate.yaml").write_text("hf_token: abc\n")
    assert main(["audit", str(tab), "-q"]) == 2
