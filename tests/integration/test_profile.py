"""`probe --profile` end to end on loaders with planted performance problems (runs torch on CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

from typer.testing import CliRunner

from datagate.cli.main import app, main
from datagate.profiler.runner import run_profile

REPO = str(Path(__file__).resolve().parents[1] / "fixtures" / "profile_repo")


@pytest.fixture(scope="module")
def profile():
    return run_profile("prof_loaders:get_loaders", pythonpath=[REPO], batches=30, timeout=240)


def _by_loader(result):
    out: dict[str, set[str]] = {}
    for f in result.findings:
        out.setdefault(f.scope.splits[0], set()).add(f.rule_code)
    return out


def test_planted_problems_found(profile):
    got = _by_loader(profile)
    assert {"LOADER_WORKER_STARVATION", "LOADER_IO_BOUND"} <= got["io"]
    assert {"LOADER_WORKER_STARVATION", "LOADER_TRANSFORM_BOUND"} <= got["transform"]
    assert "LOADER_COLLATE_OVERHEAD" in got["collate"]
    assert "LOADER_BATCH_SPIKES" in got["spiky"]
    assert "LOADER_WORKER_MEMORY_GROWTH" in got["memory"]
    assert "LOADER_SLOW_STARTUP" in got["startup"]
    assert got["clean"] == {"LOADER_PROFILE_SUMMARY"}


def test_profile_records_breakdown(profile):
    io = next(p for p in profile.raw["loaders"] if p["name"] == "io")
    assert io["sample"]["n"] >= 240 and io["collate"]["n"] >= 30
    assert io["batches"] == 30
    mem = next(p for p in profile.raw["loaders"] if p["name"] == "memory")
    assert "worker0" in mem["rss"]


def test_cli_sweep(tmp_path):
    out = tmp_path / "p.json"
    res = CliRunner().invoke(app, ["probe", "prof_loaders:get_loaders", "--pythonpath", REPO, "--kwargs",
                                   '{"kind": "io"}', "--profile", "--profile-batches", "12", "--sweep-workers",
                                   "0,2", "--out", str(out), "-q"])
    assert res.exit_code == 0, res.output
    rep = json.loads(out.read_text())
    summ = next(f for f in rep["findings"] if f["rule_code"] == "LOADER_PROFILE_SUMMARY")
    sweep = summ["details"]["sweep"]
    assert [s["num_workers"] for s in sweep] == [0, 2]
    assert sweep[1]["samples_per_s"] > sweep[0]["samples_per_s"]
    assert summ["details"]["hints"]["num_workers"] == 2


def test_cli_flag_validation():
    assert main(["probe", "x:y", "--sweep-workers", "0,2", "-q"]) == 2
    assert main(["probe", "x:y", "--profile", "--sweep-workers", "a,b", "-q"]) == 2
