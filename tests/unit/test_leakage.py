"""Leakage & distribution detectors: every seeded bug is caught, clean counterparts stay quiet."""

import io

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from datagate.core.engine import run_audit
from datagate.core.hashing import (
    MinHasher,
    band_slices,
    dhash,
    normalize_text,
    phash,
    popcount64,
    row_hashes,
    shingle_text,
)
from datagate.demo.leakage import (
    make_group,
    make_image_leak,
    make_temporal,
    make_text_leak,
    smooth_image,
)

SERIOUS = {"HIGH", "CRITICAL"}


def _by_rule(report):
    out = {}
    for f in report.findings:
        out.setdefault(f.rule_code, []).append(f)
    return out


def _serious(report, categories=("leakage", "distribution")):
    return [(f.rule_code, f.severity.value) for f in report.findings
            if f.severity.value in SERIOUS and f.category.value in categories]


# ---- primitives -----------------------------------------------------------------------------
def test_phash_survives_resize_and_jpeg_but_separates_different_images():
    rng = np.random.RandomState(3)
    a, b = smooth_image(rng), smooth_image(rng)
    buf = io.BytesIO()
    a.resize((77, 77)).save(buf, "JPEG", quality=70)
    a2 = Image.open(io.BytesIO(buf.getvalue()))
    assert bin(phash(a) ^ phash(a2)).count("1") <= 6
    assert bin(dhash(a) ^ dhash(a2)).count("1") <= 14
    assert bin(phash(a) ^ phash(b)).count("1") > 12


def test_band_slices_cover_all_bits_with_pigeonhole_property():
    for d in (0, 6, 8, 15):
        bands = band_slices(d)
        assert len(bands) == d + 1
        assert sum(w for _, w in bands) == 64
        assert bands[-1][0] + bands[-1][1] == 64


def test_popcount_matches_python():
    rng = np.random.RandomState(0)
    x = rng.randint(0, 2**63, 1000, dtype=np.int64).astype(np.uint64) * np.uint64(3)
    assert popcount64(x).tolist() == [bin(int(v)).count("1") for v in x]


def test_minhash_estimates_jaccard_and_is_deterministic():
    m1, m2 = MinHasher(seed=0), MinHasher(seed=0)
    text = "the quick brown fox jumps over the lazy dog and keeps running across the wide green field today"
    s = shingle_text(normalize_text(text))
    assert (m1.signature(s) == m2.signature(s)).all()
    edited = text.replace("lazy", "sleepy")
    est = (m1.signature(s) == m1.signature(shingle_text(normalize_text(edited)))).mean()
    assert est > 0.6
    other = shingle_text(normalize_text("completely unrelated words about astronomy and distant galaxies"))
    assert (m1.signature(s) == m1.signature(other)).mean() < 0.3


def test_row_hash_normalizes_case_whitespace_float_noise_and_column_order():
    t1 = pa.table({"a": [1.0000000001, 2.0], "b": [" Paris", "x"], "c": [None, 3]})
    t2 = pa.table({"c": [None, 3], "b": ["paris ", "y"], "a": [1.0, 2.0]})
    h1, v1 = row_hashes(t1, ["a", "b", "c"], 6)
    h2, v2 = row_hashes(t2, ["a", "b", "c"], 6)
    assert h1[0] == h2[0]
    assert h1[1] != h2[1]
    assert v1.all() and v2.all()


# ---- fixtures (a)-(f) -----------------------------------------------------------------------
def test_image_near_duplicates_across_splits(tmp_path, cfg_factory):
    report = run_audit(str(make_image_leak(tmp_path / "bug")), cfg_factory())
    near = _by_rule(report)["NEAR_DUP_IMAGE_CROSS_SPLIT"][0]
    assert near.severity.value == "HIGH" and near.affected_count == 4
    ev = near.evidence_samples[0]
    assert ev.split == "val" and ev.related_split == "train" and "copy" in ev.sample_id
    assert ev.thumbnail and ev.thumbnail.startswith("data:image/jpeg;base64,")
    clean = run_audit(str(make_image_leak(tmp_path / "clean", buggy=False)), cfg_factory())
    assert _serious(clean) == []


def test_text_near_exact_and_conflicting_duplicates(tmp_path, cfg_factory):
    report = run_audit(str(make_text_leak(tmp_path / "bug")), cfg_factory())
    rules = _by_rule(report)
    assert rules["NEAR_DUP_TEXT_CROSS_SPLIT"][0].evidence_samples[0].sample_id.endswith("te-near")
    assert rules["EXACT_DUP_CROSS_SPLIT"][0].evidence_samples[0].sample_id.endswith("te-exact")
    assert rules["CONFLICTING_LABEL_DUP"][0].severity.value == "CRITICAL"
    assert rules["REPEATED_SHORT_TEXT"][0].severity.value == "INFO"
    clean = run_audit(str(make_text_leak(tmp_path / "clean", buggy=False)), cfg_factory())
    assert _serious(clean) == []
    assert {f.rule_code for f in clean.findings} <= {"REPEATED_SHORT_TEXT"}


def test_temporal_overlap_per_series(tmp_path, cfg_factory):
    report = run_audit(str(make_temporal(tmp_path / "bug")), cfg_factory())
    rules = _by_rule(report)
    t = rules["TEMPORAL_OVERLAP"][0]
    assert t.severity.value == "HIGH" and t.affected_count == 10
    assert t.details["per_group"] is True
    assert "GROUP_OVERLAP" not in rules  # series ids spanning a chronological split are expected
    clean = run_audit(str(make_temporal(tmp_path / "clean", buggy=False)), cfg_factory())
    assert _serious(clean) == []


def test_group_overlap(tmp_path, cfg_factory):
    report = run_audit(str(make_group(tmp_path / "bug")), cfg_factory())
    g = _by_rule(report)["GROUP_OVERLAP"][0]
    assert g.severity.value == "CRITICAL" and g.details["shared_groups"] == 3
    assert g.scope.column == "user_id"
    clean = run_audit(str(make_group(tmp_path / "clean", buggy=False)), cfg_factory())
    assert _serious(clean) == []


def test_grayscale_class_shortcut(tmp_path, cfg_factory):
    report = run_audit(str(make_image_leak(tmp_path / "bug", shortcut=True)), cfg_factory())
    sc = [f for f in report.findings if f.rule_code == "SPURIOUS_SHORTCUT" and f.scope.column == "color_mode"]
    assert sc and sc[0].severity.value == "HIGH"
    assert sc[0].details["associations"][0] == {"value": "L", "label": "zebra", "count": 24, "purity": 1.0,
                                                "coverage": 1.0, "lift": 3.0}
    clean = run_audit(str(make_image_leak(tmp_path / "clean", buggy=False, shortcut=True)), cfg_factory())
    assert _serious(clean) == []


def test_quick_preset_skips_near_duplicates(tmp_path, cfg_factory):
    report = run_audit(str(make_image_leak(tmp_path)), cfg_factory(preset="quick"))
    assert "NEAR_DUP_IMAGE_CROSS_SPLIT" not in _by_rule(report)


# ---- tabular rows ---------------------------------------------------------------------------
def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_tabular_row_duplicates_across_splits_ignore_id_column(tmp_path, cfg_factory):
    rng = np.random.RandomState(0)
    rows = [(i, *np.round(rng.normal(size=4), 4), "ab"[i % 2]) for i in range(200)]
    header = "id,f1,f2,f3,f4,label\n"
    _write(tmp_path / "train.csv", header + "".join(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]}\n" for r in rows))
    test_rows = [(1000 + i, *np.round(rng.normal(size=4), 4), "ab"[i % 2]) for i in range(50)]
    test_rows[0] = (5000, *rows[7][1:])  # same features, new id
    test_rows[1] = (5001, *rows[8][1:5], "b" if rows[8][5] == "a" else "a")  # same features, flipped label
    _write(tmp_path / "test.csv", header + "".join(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]}\n" for r in test_rows))
    rules = _by_rule(run_audit(str(tmp_path), cfg_factory()))
    dup = rules["TABULAR_ROW_DUP_CROSS_SPLIT"][0]
    assert dup.severity.value == "HIGH" and dup.affected_count == 2
    assert dup.details["feature_columns"] == ["f1", "f2", "f3", "f4"]
    assert rules["CONFLICTING_LABEL_DUP"][0].affected_count == 2


def test_low_entropy_tabular_duplicates_are_downgraded(tmp_path, cfg_factory):
    header = "color,size,label\n"
    _write(tmp_path / "train.csv", header + "".join(f"{'rg'[i % 2]},{i % 3},{'xy'[i % 2]}\n" for i in range(120)))
    _write(tmp_path / "test.csv", header + "".join(f"{'rg'[i % 2]},{i % 3},{'xy'[i % 2]}\n" for i in range(40)))
    rules = _by_rule(run_audit(str(tmp_path), cfg_factory()))
    assert rules["TABULAR_ROW_DUP_CROSS_SPLIT"][0].severity.value == "WARN"
    assert "expected by chance" in rules["TABULAR_ROW_DUP_CROSS_SPLIT"][0].details["note"]


# ---- windows --------------------------------------------------------------------------------
def test_window_overlap(tmp_path, cfg_factory):
    header = "start,end,value,label\n"
    _write(tmp_path / "train.csv", header + "".join(f"{i * 10},{i * 10 + 15},{i},{i % 2}\n" for i in range(50)))
    _write(tmp_path / "val.csv", header + "".join(f"{500 + i * 10},{500 + i * 10 + 15},{i},{i % 2}\n"
                                                  for i in range(-2, 20)))
    cfg = cfg_factory(dataset={"window_start_column": "start", "window_end_column": "end"})
    rules = _by_rule(run_audit(str(tmp_path), cfg))
    w = rules["TEMPORAL_WINDOW_OVERLAP"][0]
    assert w.affected_count == 3  # windows starting at 480, 490, 500 touch train's last window [490, 505]


# ---- labels ---------------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["imbalance", "unseen", "shift", "clean"])
def test_label_distribution_rules(tmp_path, cfg_factory, case):
    rng = np.random.RandomState(1)
    train_labels = ["a"] * 300 + ["b"] * 300 + ["c"] * 300
    test_labels = ["a"] * 100 + ["b"] * 100 + ["c"] * 100
    if case == "imbalance":
        train_labels = ["a"] * 2000 + ["b"] * 900 + ["c"] * 10
    elif case == "unseen":
        test_labels = test_labels + ["d"] * 30
    elif case == "shift":
        test_labels = ["a"] * 240 + ["b"] * 40 + ["c"] * 20
    for name, labels in (("train", train_labels), ("test", test_labels)):
        _write(tmp_path / f"{name}.csv", "x,y,label\n" + "".join(
            f"{rng.normal():.5f},{rng.normal():.5f},{lab}\n" for lab in labels))
    rules = _by_rule(run_audit(str(tmp_path), cfg_factory()))
    expected = {"imbalance": "CLASS_IMBALANCE", "unseen": "UNSEEN_EVAL_LABEL", "shift": "LABEL_SHIFT"}
    dist = {r for r in rules if r in ("CLASS_IMBALANCE", "UNSEEN_EVAL_LABEL", "MISSING_EVAL_LABEL", "LABEL_SHIFT")}
    if case == "clean":
        assert dist == set()
    else:
        assert expected[case] in dist
    if case == "imbalance":
        assert rules["CLASS_IMBALANCE"][0].severity.value == "HIGH"  # 200:1 >= 5x threshold
    if case == "shift":
        assert rules["LABEL_SHIFT"][0].severity.value == "HIGH"


def test_regression_targets_skip_label_rules(tmp_path, cfg_factory):
    rng = np.random.RandomState(2)
    for name, n in (("train", 400), ("test", 100)):
        _write(tmp_path / f"{name}.csv", "x,target\n" + "".join(
            f"{rng.normal():.4f},{rng.normal() * 10 + (50 if name == 'test' else 0):.4f}\n" for _ in range(n)))
    codes = {f.rule_code for f in run_audit(str(tmp_path), cfg_factory()).findings}
    assert not codes & {"UNSEEN_EVAL_LABEL", "LABEL_SHIFT", "CLASS_IMBALANCE", "MISSING_EVAL_LABEL"}


def test_filename_groups_inferred_only_when_plausible(tmp_path, cfg_factory):
    rng = np.random.RandomState(5)
    for split, patients in (("train", range(0, 12)), ("test", range(9, 14))):
        for p in patients:
            for k in range(3):
                cls = "sick" if p % 2 else "well"
                img = smooth_image(rng, size=32)
                path = tmp_path / split / cls / f"patient{p:02d}_{k}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                img.save(path)
    g = _by_rule(run_audit(str(tmp_path), cfg_factory()))["GROUP_OVERLAP"][0]
    assert g.details["shared_groups"] == 3 and g.severity.value == "WARN"  # inferred from names -> WARN
    cfg = cfg_factory(dataset={"group_pattern": r"^(?P<g>patient\d+)_"})
    assert _by_rule(run_audit(str(tmp_path), cfg))["GROUP_OVERLAP"][0].severity.value == "CRITICAL"


def test_chance_collisions_in_one_split_are_not_critical(tmp_path, cfg_factory):
    # val keeps only two low-cardinality columns: identical rows with different labels happen by chance
    rng = np.random.RandomState(3)
    train = "".join(f"{i},{rng.randint(18, 90)},{rng.lognormal(10, .5):.2f},{'abcd'[rng.randint(4)]},{'ny'[i % 2]}\n"
                    for i in range(300))
    val = "".join(f"{i},{rng.randint(18, 90)},{'abcd'[rng.randint(4)]},{'ny'[i % 2]}\n" for i in range(1000, 1080))
    _write(tmp_path / "train.csv", "id,age,income,city,label\n" + train)
    _write(tmp_path / "val.csv", "id,age,city,label\n" + val)
    rules = _by_rule(run_audit(str(tmp_path), cfg_factory()))
    conflict = rules["CONFLICTING_LABEL_DUP"][0]
    assert conflict.severity.value == "WARN" and "expected by chance" in conflict.details["note"]


def test_many_real_duplicates_of_continuous_rows_stay_high(tmp_path, cfg_factory):
    # 10% duplicated rows used to look "low entropy" under a fixed duplicate-rate rule
    rng = np.random.RandomState(4)
    rows = [f"{rng.normal():.5f},{rng.normal():.5f},{'ab'[i % 2]}" for i in range(400)]
    train = rows + rows[:40]
    test = [f"{rng.normal():.5f},{rng.normal():.5f},{'ab'[i % 2]}" for i in range(80)] + rows[40:50]
    _write(tmp_path / "train.csv", "x1,x2,label\n" + "".join(r + "\n" for r in train))
    _write(tmp_path / "test.csv", "x1,x2,label\n" + "".join(r + "\n" for r in test))
    rules = _by_rule(run_audit(str(tmp_path), cfg_factory()))
    assert rules["TABULAR_ROW_DUP_CROSS_SPLIT"][0].severity.value == "HIGH"
