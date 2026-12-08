"""Phase 3 end to end: check-code / probe commands, combined audit with data<->code correlation, torch E2E."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from datagate.cli.main import main
from datagate.demo.leakage import make_group, make_temporal

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
BUGGY = FIXTURES / "code" / "buggy"
CLEAN = FIXTURES / "code" / "clean"
NP_LOADERS = Path(__file__).resolve().parents[2] / "src" / "datagate" / "demo" / "assets" / "buggy_repo"


def _rules(path: Path) -> list[str]:
    return [f["rule_code"] for f in json.loads(path.read_text())["findings"]]


def test_check_code_cli_exit_codes_and_outputs(tmp_path):
    out = tmp_path / "code.json"
    sarif = tmp_path / "code.sarif"
    assert main(["check-code", str(BUGGY), "-q", "--out", str(out), "--out", str(sarif)]) == 0  # HIGH < CRITICAL
    assert main(["check-code", str(BUGGY), "-q", "--fail-on", "HIGH"]) == 1
    assert main(["check-code", str(CLEAN), "-q", "--fail-on", "INFO"]) == 0
    data = json.loads(out.read_text())
    assert data["coverage_badge"] == "Code Only"
    assert len(data["findings"]) == 14
    results = json.loads(sarif.read_text())["runs"][0]["results"]
    region = results[0]["locations"][0]["physicalLocation"]["region"]
    assert region["startLine"] >= 1 and "snippet" in region
    assert main(["check-code", str(tmp_path / "nothing-here"), "-q"]) == 2


def test_check_code_target_column_flag(tmp_path):
    (tmp_path / "t.py").write_text("X = df[['age', 'price']]\n")
    out = tmp_path / "r.json"
    assert main(["check-code", str(tmp_path), "-q", "--out", str(out)]) == 0
    assert _rules(out) == []
    assert main(["check-code", str(tmp_path), "-q", "--target-column", "price", "--out", str(out)]) == 0
    assert _rules(out) == ["TARGET_LEAK_FEATURE_COL"]


def test_probe_cli(tmp_path):
    out = tmp_path / "probe.json"
    code = main(["probe", "datagate_demo_loaders:get_loaders", "--pythonpath", str(NP_LOADERS), "-q",
                 "--out", str(out)])
    assert code == 1  # NaN batch is CRITICAL
    assert sorted(_rules(out)) == ["PROBE_DOUBLE_NORMALIZED", "PROBE_NAN_INF_BATCH"]
    assert main(["probe", "x:y", "--kwargs", "[1]", "-q"]) == 2
    assert main(["probe", "x:y", "--batches", "0", "-q"]) == 2


def test_probe_links_double_normalization_to_code(tmp_path):
    out = tmp_path / "probe.json"
    main(["probe", "datagate_demo_loaders:get_loaders", "--pythonpath", str(NP_LOADERS), "--code", str(NP_LOADERS),
          "-q", "--out", str(out)])
    f = next(x for x in json.loads(out.read_text())["findings"] if x["rule_code"] == "PROBE_DOUBLE_NORMALIZED")
    assert f["details"]["linked_code"] == ["train.py:21"]  # the eval Normalize
    assert f["details"]["matched_normalization"] == "ImageNet (train.py:18)"  # literal found by the linter


def _repo(tmp_path: Path, body: str) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text(textwrap.dedent(body))
    return repo


def test_audit_with_code_links_group_leak_to_split(tmp_path):
    data = make_group(tmp_path / "data")
    repo = _repo(tmp_path, """
        import pandas as pd
        from sklearn.model_selection import train_test_split
        df = pd.read_csv("all.csv")
        train, test = train_test_split(df, test_size=0.25, random_state=0)
    """)
    out = tmp_path / "r.json"
    assert main(["audit", str(data), "--code", str(repo), "-q", "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    g = next(f for f in report["findings"] if f["rule_code"] == "GROUP_OVERLAP")
    assert g["details"]["linked_code"] == ["train.py:5"]
    assert "GroupShuffleSplit" in g["recommended_fix"] and "user_id" in g["recommended_fix"]
    assert report["coverage_badge"] == "Local Full Scan"


def test_audit_links_temporal_overlap_only_to_shuffled_split(tmp_path):
    data = make_temporal(tmp_path / "data")
    shuffled = _repo(tmp_path, """
        from sklearn.model_selection import train_test_split
        tr, va = train_test_split(df, test_size=0.2)
    """)
    out = tmp_path / "r.json"
    main(["audit", str(data), "--code", str(shuffled), "-q", "--out", str(out)])
    t = next(f for f in json.loads(out.read_text())["findings"] if f["rule_code"] == "TEMPORAL_OVERLAP")
    assert "TimeSeriesSplit" in t["recommended_fix"]
    (shuffled / "train.py").write_text("from sklearn.model_selection import train_test_split\n"
                                       "tr, va = train_test_split(df, test_size=0.2, shuffle=False)\n")
    main(["audit", str(data), "--code", str(shuffled), "-q", "--out", str(out)])
    t = next(f for f in json.loads(out.read_text())["findings"] if f["rule_code"] == "TEMPORAL_OVERLAP")
    assert "linked_code" not in t["details"]


def test_quick_preset_and_disable_apply_to_code(tmp_path):
    cfg = tmp_path / ".datagate.yaml"
    cfg.write_text("checks:\n  disable: [RANDOM_AUG_IN_EVAL]\n  severity_overrides: {DROP_LAST_EVAL_DATA: CRITICAL}\n")
    out = tmp_path / "r.json"
    assert main(["check-code", str(BUGGY), "--config", str(cfg), "-q", "--out", str(out)]) == 1
    rules = _rules(out)
    assert "RANDOM_AUG_IN_EVAL" not in rules and rules[0] == "DROP_LAST_EVAL_DATA"


def test_mini_torch_repo_end_to_end(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    data = make_group(tmp_path / "data", buggy=False)
    out, html, sarif = tmp_path / "r.json", tmp_path / "r.html", tmp_path / "r.sarif"
    code = main(["audit", str(data), "--code", str(FIXTURES / "mini_torch_repo"),
                 "--probe", "mini_torch_repo.data:get_loaders", "--pythonpath", str(FIXTURES),
                 "--probe-timeout", "120", "-q", "--out", str(out), "--out", str(html), "--out", str(sarif)])
    assert code == 1
    rules = set(_rules(out))
    assert {"TRAIN_EVAL_NORM_DRIFT", "UNSEEDED_DATALOADER_WORKERS", "PROBE_DOUBLE_NORMALIZED",
            "PROBE_NAN_INF_BATCH", "PROBE_EVAL_NONDETERMINISTIC"} <= rules
    assert not rules & {"GROUP_OVERLAP", "PROBE_LOADER_ERROR"}
    page = html.read_text()
    assert "data.py" in page and "PROBE_DOUBLE_NORMALIZED" in page
