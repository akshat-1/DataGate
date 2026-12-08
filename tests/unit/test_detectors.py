"""Detector-level tests: each seeded bug is caught, and clean data yields no findings."""

import io
import json

import numpy as np
from PIL import Image

from datagate.core.engine import run_audit


def _save(path, img, fmt="PNG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt)


def _codes(report):
    return {f.rule_code for f in report.findings}


def test_clean_image_folder_has_no_findings(tmp_path, cfg_factory):
    rng = np.random.RandomState(0)
    for split in ("train", "val"):
        for cls in ("a", "b"):
            for i in range(4):
                _save(tmp_path / split / cls / f"{i}.png",
                      Image.fromarray(rng.randint(0, 255, (24, 24, 3), dtype=np.uint8), "RGB"))
    report = run_audit(str(tmp_path), cfg_factory())
    assert report.findings == []
    assert [s.samples for s in report.dataset.splits] == [8, 8]


def test_image_bugs(tmp_path, cfg_factory):
    rng = np.random.RandomState(1)
    for i in range(6):
        _save(tmp_path / "train" / "a" / f"{i}.png", Image.fromarray(rng.randint(0, 255, (24, 24, 3), np.uint8)))
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (1, 2, 3)).save(buf, "JPEG")
    (tmp_path / "train/a/trunc.jpg").write_bytes(buf.getvalue()[:300])
    _save(tmp_path / "train/a/gray.png", Image.new("L", (24, 24)))
    _save(tmp_path / "train/a/wide.png", Image.new("RGB", (300, 20)))
    _save(tmp_path / "train/a/tiny.png", Image.new("RGB", (4, 4)))
    _save(tmp_path / "train/a/really_png.jpg", Image.new("RGB", (24, 24)))
    (tmp_path / "train/a/zero.png").write_bytes(b"")
    report = run_audit(str(tmp_path), cfg_factory())
    assert {"CORRUPT_IMAGE", "MIXED_IMAGE_MODES", "EXTREME_ASPECT_RATIO", "TINY_IMAGE", "EXT_FORMAT_MISMATCH",
            "ZERO_BYTE_FILE"} <= _codes(report)
    corrupt = next(f for f in report.findings if f.rule_code == "CORRUPT_IMAGE")
    assert corrupt.evidence_samples[0].sample_id.endswith("trunc.jpg")


def test_image_mode_drift_between_splits(tmp_path, cfg_factory):
    for i in range(3):
        _save(tmp_path / "train/a" / f"{i}.png", Image.new("RGB", (20, 20), (i, 0, 0)))
        _save(tmp_path / "test/a" / f"{i}.png", Image.new("L", (20, 20), i))
    assert "IMAGE_SHAPE_DRIFT" in _codes(run_audit(str(tmp_path), cfg_factory()))


def test_text_bugs(tmp_path, cfg_factory):
    rows = [{"text": f"A perfectly ordinary sentence about data quality number {i}.", "label": "x"}
            for i in range(10)]
    rows += [{"text": "", "label": "x"}, {"text": "Bad � char here in this text sample", "label": "y"},
             {"text": "CafÃ© mojibake here in a sentence", "label": "y"}, {"text": "bell\x07 inside text", "label": None}]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report = run_audit(str(tmp_path), cfg_factory())
    assert {"EMPTY_TEXT", "REPLACEMENT_CHARS", "MOJIBAKE", "CONTROL_CHARS", "MISSING_LABEL"} <= _codes(report)
    assert report.dataset.modality == "text"


def test_tabular_header_and_null_columns(tmp_path, cfg_factory):
    (tmp_path / "train.csv").write_text("Unnamed: 0,a,a,empty,label\n0,1,2,,x\n1,2,3,,y\n")
    report = run_audit(str(tmp_path), cfg_factory())
    assert {"HEADER_ISSUE", "ALL_NULL_COLUMN"} <= _codes(report)


def test_headerless_csv(tmp_path, cfg_factory):
    (tmp_path / "data.csv").write_text("1.0,2.0,3\n4.0,5.0,6\n7.0,8.5,9\n")
    assert "POSSIBLY_HEADERLESS" in _codes(run_audit(str(tmp_path), cfg_factory()))


def test_split_column_and_single_split(tmp_path, cfg_factory):
    (tmp_path / "all.csv").write_text("f,label,split\n1,a,train\n2,b,train\n3,a,test\n4,b,validation\n")
    report = run_audit(str(tmp_path), cfg_factory())
    assert [(s.name, s.samples) for s in report.dataset.splits] == [("train", 2), ("val", 1), ("test", 1)]
    (tmp_path / "all.csv").write_text("f,label\n1,a\n2,b\n")
    single = run_audit(str(tmp_path), cfg_factory())
    assert [s.name for s in single.dataset.splits] == ["train"] and single.findings == []


def test_split_filter(tmp_path, cfg_factory):
    for s in ("train", "val", "test"):
        (tmp_path / f"{s}.csv").write_text("f,label\n1,a\n2,b\n")
    report = run_audit(str(tmp_path), cfg_factory(), split_filter=["train", "test"])
    assert [s.name for s in report.dataset.splits] == ["train", "test"]


def test_hf_arrow_directory(tmp_path, cfg_factory):
    import pyarrow as pa

    (tmp_path / "dataset_dict.json").write_text(json.dumps({"splits": ["train", "test"]}))
    for split, labels in (("train", [0, 1, 1]), ("test", [0, 1])):
        d = tmp_path / split
        d.mkdir()
        (d / "dataset_info.json").write_text("{}")
        table = pa.table({"text": [f"sample text number {i} with enough words" for i in range(len(labels))],
                          "label": labels})
        with pa.OSFile(str(d / "data-00000-of-00001.arrow"), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as w:
            w.write_table(table)
    report = run_audit(str(tmp_path), cfg_factory())
    assert [(s.name, s.samples) for s in report.dataset.splits] == [("train", 3), ("test", 2)]


def test_broken_symlink_and_unreadable(tmp_path, cfg_factory):
    (tmp_path / "train.csv").write_text("f,label\n1,a\n")
    (tmp_path / "test.csv").symlink_to(tmp_path / "missing.csv")
    report = run_audit(str(tmp_path), cfg_factory())
    unreadable = next(f for f in report.findings if f.rule_code == "UNREADABLE_PATH")
    assert "broken symlink" in unreadable.evidence_samples[0].detail


def test_local_zip_with_bomb_member(tmp_path, cfg_factory):
    from tests.support.fixtures import zip_bomb_bytes

    (tmp_path / "data.zip").write_bytes(zip_bomb_bytes(20))
    report = run_audit(str(tmp_path / "data.zip"), cfg_factory())
    assert "OVERSIZED_MEMBER" in _codes(report)
    assert report.dataset.total_samples == 2


def test_severity_override_and_disable(tmp_path, cfg_factory):
    (tmp_path / "train.csv").write_text("f,c,label\n1,k,a\n2,k,b\n")
    cfg = cfg_factory(checks={"severity_overrides": {"CONSTANT_FEATURE": "HIGH"}}, fail_on="HIGH")
    report = run_audit(str(tmp_path), cfg)
    assert report.findings[0].severity.value == "HIGH" and report.exit_code == 1
    cfg = cfg_factory(checks={"disable": ["CONSTANT_FEATURE"]})
    assert run_audit(str(tmp_path), cfg).findings == []
