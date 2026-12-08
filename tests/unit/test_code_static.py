"""Static pipeline linter: exact rule sets on the buggy corpus, silence on the clean corpus."""

from pathlib import Path

import pytest

from datagate.checks.code_static.engine import analyze_code

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "code"

EXPECTED = {
    "tv_transforms.py": {("RANDOM_AUG_IN_EVAL", 11), ("TRAIN_EVAL_NORM_DRIFT", 9)},
    "dict_transforms.py": {("TRAIN_EVAL_NORM_DRIFT", 9)},
    "branch_albumentations.py": {("RANDOM_AUG_IN_EVAL", 8)},
    "loaders.py": {("EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", 7), ("EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", 8),
                   ("DROP_LAST_EVAL_DATA", 8)},
    "workers.py": {("UNSEEDED_DATALOADER_WORKERS", 32), ("UNSEEDED_DATALOADER_WORKERS", 34)},
    "fit_split.py": {("FIT_BEFORE_SPLIT", 10), ("FIT_BEFORE_SPLIT", 16)},
    "target_leak.py": {("TARGET_LEAK_FEATURE_COL", 5), ("TARGET_LEAK_FEATURE_COL", 10),
                       ("TARGET_LEAK_FEATURE_COL", 11)},
}


@pytest.fixture(scope="module")
def buggy():
    return analyze_code([str(CORPUS / "buggy")])


@pytest.mark.parametrize("file", sorted(EXPECTED))
def test_buggy_file_exact_rules(buggy, file):
    got = {(f.rule_code, f.locations[0].line) for f in buggy.findings if f.locations[0].file == file}
    assert got == EXPECTED[file]


def test_clean_corpus_has_no_findings():
    res = analyze_code([str(CORPUS / "clean")])
    assert res.findings == [], [(f.rule_code, f.summary) for f in res.findings]


def test_severity_variants(buggy):
    sev = {(f.locations[0].file, f.locations[0].line): f.severity.value for f in buggy.findings}
    assert sev[("workers.py", 32)] == "HIGH"  # RNG object copied into workers
    assert sev[("workers.py", 34)] == "WARN"  # global RNG, argparse default 8 workers
    assert sev[("target_leak.py", 11)] == "WARN"  # post-outcome column name only


def test_findings_carry_code_locations_and_details(buggy):
    f = next(x for x in buggy.findings if x.rule_code == "TRAIN_EVAL_NORM_DRIFT" and x.locations[0].file == "tv_transforms.py")
    assert "T.Compose" in f.locations[0].snippet
    assert any("Normalize mean/std differ" in d for d in f.details["differences"])
    d = next(x for x in buggy.findings if x.locations[0].file == "dict_transforms.py")
    assert any("224x224 vs eval 200x200" in x for x in d.details["differences"])


def test_parse_errors_and_suppression(tmp_path):
    (tmp_path / "bad.py").write_text("def broken(:\n")
    (tmp_path / "bom.py").write_bytes(b"\xef\xbb\xbfx = 1\n")  # UTF-8 BOM is valid Python
    (tmp_path / "ok.py").write_text(
        "import torchvision.transforms as T\n"
        "val_tf = T.Compose([T.RandomCrop(32), T.ToTensor()])  # datagate: ignore\n"
        "test_tf = T.Compose([T.RandomCrop(32), T.ToTensor()])\n")
    res = analyze_code([str(tmp_path)])
    assert {(f.rule_code, f.locations[0].file, f.locations[0].line) for f in res.findings} == {
        ("CODE_PARSE_ERROR", "bad.py", 1), ("RANDOM_AUG_IN_EVAL", "ok.py", 3)}
    res = analyze_code([str(tmp_path)], ignore_rules=["CODE_PARSE_ERROR", "RANDOM_AUG_IN_EVAL"])
    assert res.findings == []


def test_excluded_directories_and_target_columns(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "x.py").write_text("import torchvision.transforms as T\nval_tf = T.Compose([T.RandomCrop(3)])\n")
    (tmp_path / "train.py").write_text("X = df.drop(columns=['id'])\n")
    res = analyze_code([str(tmp_path)], target_columns=["price"])
    assert res.files == ["train.py"]
    assert res.findings == []  # no y = df[...] in scope: configured target alone is not enough for drop()
    (tmp_path / "train.py").write_text("y = df['price']\nX = df.drop(columns=['id'])\n")
    assert [f.rule_code for f in analyze_code([str(tmp_path)]).findings] == ["TARGET_LEAK_FEATURE_COL"]
