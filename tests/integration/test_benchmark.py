"""P5.5: `datagate benchmark` scores seeded scenarios offline and writes a reproducible scorecard."""

import json
import os
import sys

import pytest

from datagate.bench.runner import Outcome, run_benchmark, score, strip_volatile
from datagate.bench.scenarios import CATEGORIES, SCENARIOS, get_scenario
from datagate.cli.main import main
from datagate.core import errors
from datagate.core.rules import RULES

# full benchmark runs take ~30 s on Linux but several minutes on hosted macOS/Windows runners
pytestmark = pytest.mark.timeout(900)

JOBS = min(4 if sys.platform == "win32" else 8, os.cpu_count() or 1)  # Windows runners have a small commit limit


def test_scenario_catalogue_covers_the_plan():
    names = [s.name for s in SCENARIOS]
    assert len(names) == len(set(names)) and len(names) >= 32
    by_cat = {c: [s for s in SCENARIOS if s.category == c] for c in CATEGORIES}
    minimum = {"integrity": 8, "leakage": 9, "distribution": 5, "remote": 5, "code": 7, "probe": 5, "benign": 8}
    assert all(len(by_cat[c]) >= n for c, n in minimum.items()), {c: len(v) for c, v in by_cat.items()}
    for s in SCENARIOS:
        assert s.benign == (not s.expected) and s.description
        for code in s.expected | s.allowed | s.forbidden:
            assert (code in RULES) if not code.startswith("error:") else hasattr(errors, code[6:]), code


def test_scoring_rules():
    seeded, benign = get_scenario("corrupt_jpeg"), get_scenario("benign_clean_images")
    ok = score(Outcome(seeded, {"found": {"CORRUPT_IMAGE": "HIGH", "MIXED_IMAGE_MODES": "WARN"}}, 1.0))
    assert ok["passed"] and not ok["missed"]
    extra = score(Outcome(seeded, {"found": {"CORRUPT_IMAGE": "HIGH", "GROUP_OVERLAP": "CRITICAL"}}, 1.0))
    assert not extra["passed"] and extra["unexpected"] == ["GROUP_OVERLAP"]
    crash = score(Outcome(seeded, {"found": {}, "error": "crash:worker exit 1"}, 1.0))
    assert not crash["passed"] and crash["missed"] == ["CORRUPT_IMAGE"]
    assert not score(Outcome(benign, {"found": {"LABEL_SHIFT": "HIGH"}}, 1.0))["passed"]
    assert score(Outcome(benign, {"found": {"REPEATED_SHORT_TEXT": "INFO"}}, 1.0))["passed"]
    gated = score(Outcome(get_scenario("remote_hf_gated"), {"found": {}, "error": "GatedRepo"}, 1.0))
    assert gated["passed"]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    code = main(["benchmark", "--out", str(out), "--jobs", str(JOBS), "-q"])
    return code, out, json.loads((out / "scorecard.json").read_text())


def test_full_benchmark_passes_offline(full_run):
    code, out, card = full_run
    s = card["summary"]
    failed = [{k: r.get(k) for k in ("name", "error", "missed", "unexpected", "found")}
              for r in card.get("scenarios", card.get("records", [])) if not r.get("passed")]
    diag = {n: (card["perf"]["scenarios"].get(n, {}).get("wall_seconds"), card.get("diagnostics", {}).get(n))
            for n in s["failed"]}
    assert code == 0, (failed, diag)
    assert s["passed"] == s["scenarios"] == len(SCENARIOS)
    assert s["recall"] == 1.0 and s["benign_false_positive_rate"] == 0.0
    assert set(s["recall_by_rule"]) >= {"CORRUPT_IMAGE", "NEAR_DUP_IMAGE_CROSS_SPLIT", "error:GatedRepo",
                                        "PROBE_DOUBLE_NORMALIZED", "FIT_BEFORE_SPLIT"}
    perf = card["perf"]["scenarios"]["tabular_row_dup"]
    assert perf["peak_rss_mb"] and perf["wall_seconds"] > 0 and perf["samples_per_second"]
    md = (out / "scorecard.md").read_text()
    assert "| Scenarios passed |" in md and "`remote_hf_gated`" in md
    assert len(list((out / "reports").glob("*.json"))) >= len(SCENARIOS) - 3  # error scenarios have no report
    assert not (out / "work").exists()


def test_scorecard_is_reproducible(full_run, tmp_path):
    _, _, card = full_run
    subset = ["remote_*", "probe_double_normalized", "path_prefix_group", "benign_clean_text", "code_target_leak"]
    again = run_benchmark(tmp_path, only=subset, jobs=2)
    rerun = {r["name"]: r for r in strip_volatile(again)["scenarios"]}
    first = {r["name"]: r for r in card["scenarios"] if r["name"] in rerun}
    assert len(rerun) >= 9 and rerun == first
    assert json.dumps(strip_volatile(again), sort_keys=True) == json.dumps(
        strip_volatile(run_benchmark(tmp_path / "b", only=subset, jobs=1)), sort_keys=True)


def test_relative_out_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    card = run_benchmark(__import__("pathlib").Path("rel-out"), only=["code_target_leak"])
    assert card["summary"]["passed"] == 1 and (tmp_path / "rel-out" / "scorecard.md").exists()


def test_cli_list_and_filters(tmp_path, capsys):
    assert main(["benchmark", "--list", "--only", "probe"]) == 0
    listed = capsys.readouterr().out
    assert "probe_nan_batch" in listed and "corrupt_jpeg" not in listed
    assert main(["benchmark", "--only", "no_such_*", "--out", str(tmp_path)]) == 2



def test_public_audit_template_fills_from_report(tmp_path, cfg_factory):
    from pathlib import Path

    from datagate.bench.public_audit import render_file
    from datagate.core.engine import run_audit
    from datagate.demo.leakage import make_group

    report = run_audit(str(make_group(tmp_path / "ds", 0, buggy=True)), cfg_factory())
    (tmp_path / "r.json").write_text(report.model_dump_json())
    template = Path(__file__).resolve().parents[2] / "benchmarks" / "public_audits" / "TEMPLATE.md"
    page = render_file(tmp_path / "r.json", template, title="group demo", command="datagate audit ds")
    assert "# Public audit: group demo" in page and "`GROUP_OVERLAP`" in page
    assert "{{" not in page and "Local full scan" in page


def test_out_of_memory_crash_is_retried_alone(tmp_path, monkeypatch):
    from datagate.bench import runner

    calls: list[str] = []

    def fake_run_one(sc, work_root, seed, timeout, keep_work, reports_dir):
        calls.append(sc.name)
        if calls.count(sc.name) == 1:
            return Outcome(sc, {"found": {}, "error": "crash:MemoryError", "diagnostics": "MemoryError"}, 1.0)
        return Outcome(sc, {"found": {r: "HIGH" for r in sc.expected}, "error": None}, 1.0)

    monkeypatch.setattr(runner, "_run_one", fake_run_one)
    card = run_benchmark(tmp_path, only=["corrupt_jpeg"], jobs=2)
    assert calls == ["corrupt_jpeg", "corrupt_jpeg"]
    assert card["summary"]["passed"] == 1
