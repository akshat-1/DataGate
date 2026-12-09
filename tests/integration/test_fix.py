"""P5.4 exit gate: `datagate fix` -> re-audit with the manifest/exclusions -> no leakage; raw files untouched."""

import ast
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from datagate.checks.code_static.engine import analyze_code
from datagate.cli.main import main
from datagate.core.engine import run_audit
from datagate.remediation.code_patches import build_code_diff
from datagate.remediation.fixer import plan_fix, write_outputs
from tests.support.fixtures import csv_bytes

CROSS = {"EXACT_DUP_CROSS_SPLIT", "TABULAR_ROW_DUP_CROSS_SPLIT", "NEAR_DUP_TEXT_CROSS_SPLIT",
         "NEAR_DUP_IMAGE_CROSS_SPLIT", "CONFLICTING_LABEL_DUP", "GROUP_OVERLAP", "TEMPORAL_OVERLAP"}
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _rows(n, seed, users, start=0, t0=None):
    rng = np.random.default_rng(seed)
    cols = {
        "id": [f"s{seed}-{start + i}" for i in range(n)],
        "user_id": [f"u{u}" for u in rng.choice(users, size=n)],
        "x1": rng.normal(size=n).round(6),
        "x2": rng.normal(3, 2, size=n).round(6),
        "label": rng.choice(["a", "b", "c"], size=n),
    }
    if t0 is not None:
        cols["timestamp"] = [f"2024-{1 + (t0 + i) // 28 % 12:02d}-{1 + (t0 + i) % 28:02d}" for i in range(n)]
    return pa.table(cols)


def _checksums(root: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.is_file()}


def _leaks(report):
    return {f.rule_code for f in report.findings} & CROSS


def test_group_resplit_removes_group_and_duplicate_leakage(tmp_path, cfg_factory):
    data = tmp_path / "ds"
    data.mkdir()
    train = _rows(600, 1, np.arange(0, 60))
    test = _rows(200, 2, np.arange(50, 80))  # users 50-59 appear in both splits
    dup = train.slice(0, 15).set_column(0, "id", pa.array([f"dup-{i}" for i in range(15)]))
    test = pa.concat_tables([test, dup])
    (data / "train.csv").write_bytes(csv_bytes(train))
    (data / "test.csv").write_bytes(csv_bytes(test))
    before = _checksums(data)

    cfg = cfg_factory()
    original = run_audit(str(data), cfg)
    assert {"GROUP_OVERLAP", "TABULAR_ROW_DUP_CROSS_SPLIT"} <= _leaks(original)
    plan, _ = plan_fix(str(data), cfg, report=original)
    assert plan.strategy == "group"
    paths = write_outputs(plan, tmp_path / "fixes")

    fixed = run_audit(str(data), cfg_factory(dataset={"split_manifest": str(paths["manifest"]),
                                                       "exclude_ids": str(paths["exclude"])}))
    assert not _leaks(fixed), [f.summary for f in fixed.findings if f.rule_code in CROSS]
    sizes = {s.name: s.samples for s in fixed.dataset.splits}
    assert abs(sizes["train"] / sum(sizes.values()) - 600 / 815) < 0.05  # proportions kept
    assert any("virtual fixes applied" in n for n in fixed.dataset.inferences)
    assert _checksums(data) == before  # nothing was modified


def test_dedup_keeps_official_split_and_excludes_eval_copies(tmp_path, cfg_factory):
    data = tmp_path / "ds"
    data.mkdir()
    rng = np.random.default_rng(5)
    texts = [f"review number {i}: " + " ".join(rng.choice(["good", "bad", "plot", "actor", "long", "film"], 12))
             for i in range(300)]
    train = pa.table({"text": texts[:240], "label": [i % 2 for i in range(240)]})
    test = pa.table({"text": texts[240:] + texts[:10], "label": [i % 2 for i in range(60)] + [i % 2 for i in range(10)]})
    import pyarrow.json  # noqa: F401  (jsonl writer below)
    for name, t in (("train", train), ("test", test)):
        (data / f"{name}.jsonl").write_text("".join(
            __import__("json").dumps(r) + "\n" for r in t.to_pylist()))
    cfg = cfg_factory()
    plan, scanned = plan_fix(str(data), cfg)
    assert plan.strategy == "dedup" and "EXACT_DUP_CROSS_SPLIT" in _leaks(scanned)
    assert len(plan.excluded) == 10 and all(plan.original[i] == "test" for i in plan.excluded)
    assert not plan.moved
    paths = write_outputs(plan, tmp_path / "fx")
    fixed = run_audit(str(data), cfg_factory(dataset={"exclude_ids": str(paths["exclude"])}))
    assert not _leaks(fixed)
    assert {s.name: s.samples for s in fixed.dataset.splits} == {"train": 240, "test": 60}


def test_time_strategy_with_embargo(tmp_path, cfg_factory):
    data = tmp_path / "ds"
    data.mkdir()
    # no series id: with one, overlap is judged per series and disjoint users would not overlap
    train = _rows(300, 3, np.arange(1000), t0=0).drop_columns(["user_id"])
    test = _rows(100, 4, np.arange(1000, 2000), t0=150).drop_columns(["user_id"])  # inside train's date range
    (data / "train.csv").write_bytes(csv_bytes(train))
    (data / "test.csv").write_bytes(csv_bytes(test))
    cfg = cfg_factory(dataset={"timestamp_column": "timestamp"})
    original = run_audit(str(data), cfg)
    assert "TEMPORAL_OVERLAP" in _leaks(original)
    plan, _ = plan_fix(str(data), cfg, report=original, embargo=3)
    assert plan.strategy == "time"
    assert any("embargo" in plan.reasons[i] for i in plan.excluded)
    paths = write_outputs(plan, tmp_path / "fx")
    fixed = run_audit(str(data), cfg_factory(dataset={"timestamp_column": "timestamp",
                                                       "split_manifest": str(paths["manifest"]),
                                                       "exclude_ids": str(paths["exclude"])}))
    assert "TEMPORAL_OVERLAP" not in _leaks(fixed)


def test_conflicting_labels_are_always_excluded(tmp_path, cfg_factory):
    data = tmp_path / "ds"
    data.mkdir()
    train = _rows(200, 6, np.arange(200))
    clash = train.slice(0, 5).set_column(0, "id", pa.array([f"c-{i}" for i in range(5)]))
    clash = clash.set_column(clash.column_names.index("label"), "label", pa.array(["zzz"] * 5))
    (data / "train.csv").write_bytes(csv_bytes(pa.concat_tables([train, clash])))
    (data / "test.csv").write_bytes(csv_bytes(_rows(60, 7, np.arange(500, 600))))
    plan, _ = plan_fix(str(data), cfg_factory(), strategy="dedup")
    reasons = {plan.ids[i]: plan.reasons[i] for i in plan.excluded}
    assert len(reasons) == 10 and all("conflicting labels" in r for r in reasons.values())


def test_code_patches_apply_cleanly_and_clear_findings(tmp_path):
    repo = tmp_path / "code"
    shutil.copytree(FIXTURES / "code" / "buggy", repo)
    before = analyze_code([str(repo)])
    diff, skipped = build_code_diff(before.findings, repo)
    assert diff.startswith("--- a/")
    (tmp_path / "fix.diff").write_text(diff)
    proc = subprocess.run(["patch", "-p1", "-i", str(tmp_path / "fix.diff")], cwd=repo, capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    for py in repo.glob("*.py"):
        ast.parse(py.read_text())  # every patched file still parses
    after = analyze_code([str(repo)])
    fixed_rules = {"DROP_LAST_EVAL_DATA", "EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", "UNSEEDED_DATALOADER_WORKERS",
                   "RANDOM_AUG_IN_EVAL"}
    count = {r: sum(f.rule_code == r for f in before.findings) for r in fixed_rules}
    left = {r: sum(f.rule_code == r for f in after.findings) for r in fixed_rules}
    assert all(left[r] < count[r] or count[r] == 0 for r in fixed_rules), (count, left, skipped)
    assert sum(left.values()) <= len(skipped)  # whatever remains was reported as needing a manual fix
    assert "TODO(datagate fix): FIT_BEFORE_SPLIT" in (repo / "fit_split.py").read_text()


def test_cli_fix_writes_files_and_patches(tmp_path):
    data = tmp_path / "ds"
    data.mkdir()
    train = _rows(300, 8, np.arange(0, 40))
    (data / "train.csv").write_bytes(csv_bytes(train))
    (data / "test.csv").write_bytes(csv_bytes(_rows(100, 9, np.arange(30, 50))))
    code = tmp_path / "code"
    shutil.copytree(FIXTURES / "mini_torch_repo", code, ignore=shutil.ignore_patterns("__pycache__"))
    out = tmp_path / "out"
    assert main(["fix", str(data), "--out-dir", str(out), "--code", str(code), "-q"]) == 0
    for name in ("splits_manifest.csv", "exclude_ids.json", "fix_summary.json", "code_fixes.diff"):
        assert (out / name).exists(), name
    assert "worker_init_fn=seed_worker" in (out / "code_fixes.diff").read_text()
    assert main(["audit", str(data), "--manifest", str(out / "splits_manifest.csv"),
                 "--exclude", str(out / "exclude_ids.json"), "--out", str(out / "after.json"), "-q"]) in (0, 1)
    after = (out / "after.json").read_text()
    assert "GROUP_OVERLAP" not in after and "virtual fixes applied" in after
    assert main(["fix", str(data), "--strategy", "magic", "-q", "--out-dir", str(out)]) == 2


@pytest.mark.parametrize("ratios", ["0.7,0.3", "0.8,0.1,0.1"])
def test_explicit_ratios_create_named_splits(tmp_path, cfg_factory, ratios):
    from datagate.remediation.fixer import parse_ratios

    data = tmp_path / "ds"
    data.mkdir()
    (data / "train.csv").write_bytes(csv_bytes(_rows(500, 10, np.arange(100))))
    plan, _ = plan_fix(str(data), cfg_factory(), strategy="group", ratios=parse_ratios(ratios))
    sizes = plan.summary()["split_sizes"]
    expected = [float(r) for r in ratios.split(",")]
    assert list(sizes) == (["train", "test"] if len(expected) == 2 else ["train", "val", "test"])
    for (name, n), r in zip(sizes.items(), expected, strict=True):
        assert abs(n / 500 - r) < 0.06, (name, n)
