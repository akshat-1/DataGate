import pyarrow as pa
import pytest

from datagate.config.schema import DatasetConfig
from datagate.connectors.filetree import Entry
from datagate.connectors.layout import file_format, infer_roles, label_from_path, plan_layout, split_from_path
from datagate.core.errors import DatasetLayoutError
from datagate.core.records import Modality


@pytest.mark.parametrize("path,split", [
    ("train.csv", "train"), ("data/train-00000-of-00002.parquet", "train"), ("valid/x.jsonl", "val"),
    ("images/validation/cat/1.png", "val"), ("sub_test.csv", "test"), ("attest.csv", None),
    ("contrain/a.csv", None), ("dev.tsv", "val"), ("holdout.parquet", "test"),
    ("val/cat/copy_of_train.png", "val"), ("train_images/test_a.png", "train"), ("data/x/val-1.parquet", "val"),
])
def test_split_tokens(path, split):
    assert split_from_path(path) == split


@pytest.mark.parametrize("path,fmt", [
    ("a.csv", "csv"), ("a.CSV.gz", "csv.gz"), ("a.jsonl.bz2", "jsonl.bz2"), ("a.parquet", "parquet"),
    ("x.tar.gz", "tar"), ("x.tgz", "tar"), ("x.zip", "zip"), ("x.JPG", "image"), ("x.txt", "text"),
    ("x.parquet.gz", None), ("README.md", None),
])
def test_formats(path, fmt):
    assert file_format(path) == fmt


def test_labels_from_folders():
    assert label_from_path("train/cat/1.png") == "cat"
    assert label_from_path("train/1.png") is None
    assert label_from_path("images/1.png") is None
    assert label_from_path("1.png") is None


def test_tabular_ignores_untagged_when_split_files_exist():
    plan = plan_layout([Entry("train.csv", 10), Entry("test.csv", 10), Entry("sample_submission.csv", 5)],
                       DatasetConfig())
    assert [t.path for t in plan.file_tasks] == ["train.csv", "test.csv"]
    assert any("sample_submission" in n for n in plan.inferences)


def test_image_majority_and_zero_byte():
    entries = [Entry(f"train/c{i % 2}/{i}.png", 100) for i in range(6)] + [Entry("train/c0/e.png", 0),
                                                                           Entry("meta.csv", 10)]
    plan = plan_layout(entries, DatasetConfig())
    assert plan.kind == "image" and len(plan.sample_tasks) == 6 and len(plan.zero_byte) == 1


def test_configured_splits():
    entries = [Entry("a/part1.csv", 1), Entry("b/part2.csv", 1)]
    plan = plan_layout(entries, DatasetConfig(splits={"train": "a", "test": "b"}))
    assert {t.path: t.split for t in plan.file_tasks} == {"a/part1.csv": "train", "b/part2.csv": "test"}


def test_no_data_files():
    with pytest.raises(DatasetLayoutError):
        plan_layout([Entry("README.md", 3)], DatasetConfig())


def test_role_inference():
    t = pa.table({"uid": [1, 2, 3], "user_id": ["u1", "u1", "u2"], "review": ["long text " * 10] * 2 + ["x" * 80],
                  "target": [0, 1, 0], "created_at": ["2024-01-01"] * 3, "split": ["train", "val", "train"]})
    roles, modality, notes = infer_roles(t, DatasetConfig())
    assert roles.label == "target" and roles.group == "user_id" and roles.text == "review"
    assert roles.timestamp == "created_at" and roles.split == "split"
    assert modality == Modality.TEXT and notes


def test_explicit_missing_column_errors():
    with pytest.raises(DatasetLayoutError):
        infer_roles(pa.table({"a": [1]}), DatasetConfig(label_column="nope"))
