"""Kaggle and Google Drive connectors against local emulators (no network)."""

import json

import pytest

from datagate.core.engine import run_audit
from datagate.core.errors import AuthRequired, PrivateOrDeleted, RateLimited, RulesNotAccepted
from tests.support.fake_hosts import mount_gdrive_file, mount_gdrive_folder, mount_kaggle
from tests.support.fixtures import csv_bytes, parquet_bytes, png_bytes, tabular_table
from tests.support.mock_http import MockServer


@pytest.fixture
def storage():
    s = MockServer(host="127.0.0.2").start()
    yield s
    s.stop()


@pytest.fixture
def kaggle_env(server, monkeypatch, tmp_path):
    monkeypatch.setenv("DATAGATE_KAGGLE_API", server.url("/api/v1"))
    cfg_dir = tmp_path / "kag"
    cfg_dir.mkdir()
    (cfg_dir / "kaggle.json").write_text(json.dumps({"username": "alice", "key": "kag-secret-key-0042"}))
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg_dir))
    return server


def test_kaggle_dataset_manifest_and_signed_redirect(kaggle_env, storage, cfg_factory):
    files = {"train.csv": csv_bytes(tabular_table(400, 1)), "test.csv": csv_bytes(tabular_table(100, 2)),
             "README.md": b"# hi"}
    mount_kaggle(kaggle_env, storage, files=files, page_size=1)
    report = run_audit("https://www.kaggle.com/datasets/alice/ds", cfg_factory())
    assert {s.name: s.samples for s in report.dataset.splits} == {"train": 400, "test": 100}
    assert report.remote.provider == "kaggle" and report.remote.is_complete_scan
    api = [r for r in kaggle_env.log if r.path.startswith("/api/v1/")]
    assert api and all(r.headers.get("authorization", "").startswith("Basic ") for r in api)
    assert storage.log and all("authorization" not in r.headers for r in storage.log)  # creds never leave the API
    dumped = report.model_dump_json()
    assert "kag-secret-key-0042" not in dumped and "sig123secret" not in dumped


def test_kaggle_remote_files_filter_and_parquet_range(kaggle_env, storage, cfg_factory):
    files = {"a/train.parquet": parquet_bytes(tabular_table(5000, 1), 1000),
             "b/train.csv": csv_bytes(tabular_table(50, 2))}
    mount_kaggle(kaggle_env, storage, files=files)
    report = run_audit("kaggle://alice/ds", cfg_factory(remote={"files": ["*.parquet"], "max_samples": 1000}))
    assert report.dataset.total_samples == 1000 and not report.remote.is_complete_scan
    assert any(r.range for r in storage.log)  # parquet read via Range on the signed URL


def test_kaggle_zipped_on_serve_file_is_read_as_archive(kaggle_env, storage, cfg_factory):
    mount_kaggle(kaggle_env, storage, files={"train.csv": csv_bytes(tabular_table(300, 3))}, zipped={"train.csv"})
    report = run_audit("https://www.kaggle.com/datasets/alice/ds", cfg_factory())
    assert report.dataset.total_samples == 300


def test_kaggle_competition_rules_not_accepted(kaggle_env, storage, cfg_factory):
    mount_kaggle(kaggle_env, storage, files={"train.csv": b"a,label\n1,x\n"}, competition="titanic",
                 rules_accepted=False)
    with pytest.raises(RulesNotAccepted) as info:
        run_audit("https://www.kaggle.com/competitions/titanic/data", cfg_factory())
    assert "kaggle.com/competitions/titanic/rules" in info.value.hint


def test_kaggle_competition_ok(kaggle_env, storage, cfg_factory):
    mount_kaggle(kaggle_env, storage, files={"train.csv": csv_bytes(tabular_table(120, 4))}, competition="titanic")
    report = run_audit("https://www.kaggle.com/competitions/titanic", cfg_factory())
    assert report.dataset.total_samples == 120


def test_kaggle_missing_credentials(server, monkeypatch, cfg_factory):
    monkeypatch.setenv("DATAGATE_KAGGLE_API", server.url("/api/v1"))
    with pytest.raises(AuthRequired) as info:
        run_audit("https://www.kaggle.com/datasets/alice/ds", cfg_factory())
    assert "chmod 600" in info.value.hint


# ---- Google Drive ---------------------------------------------------------------------------
@pytest.fixture
def drive(server, monkeypatch):
    for var in ("DATAGATE_GDRIVE_USERCONTENT", "DATAGATE_GDRIVE_WEB", "DATAGATE_GDRIVE_DOCS"):
        monkeypatch.setenv(var, server.base)
    monkeypatch.setenv("DATAGATE_GDRIVE_API", server.url("/drive/v3"))
    return server


FID = "1AbCdEfGhIjKlMnOp"


def test_gdrive_file_direct(drive, cfg_factory):
    mount_gdrive_file(drive, FID, "train.csv", csv_bytes(tabular_table(200, 1)))
    report = run_audit(f"https://drive.google.com/file/d/{FID}/view?usp=sharing", cfg_factory())
    assert report.dataset.total_samples == 200 and report.remote.provider == "gdrive"


def test_gdrive_large_file_confirm_flow(drive, cfg_factory):
    mount_gdrive_file(drive, FID, "data.parquet", parquet_bytes(tabular_table(3000, 2), 500), large=True)
    report = run_audit(f"https://drive.google.com/uc?id={FID}&export=download", cfg_factory())
    assert report.dataset.total_samples == 3000
    assert any("confirm=t" in r.path for r in drive.log)


@pytest.mark.parametrize("mode,exc", [("private", PrivateOrDeleted), ("quota", RateLimited)])
def test_gdrive_errors(drive, cfg_factory, mode, exc):
    mount_gdrive_file(drive, FID, "train.csv", b"a,label\n1,x\n", mode=mode)
    with pytest.raises(exc) as info:
        run_audit(f"https://drive.google.com/file/d/{FID}/view", cfg_factory())
    if mode == "private":
        assert "Anyone with the link" in info.value.hint


def _image_tree():
    tree = {}
    for split in ("train", "val"):
        for cls, color in (("cat", (200, 30, 30)), ("dog", (30, 30, 200))):
            for i in range(3):
                tree[f"{split}/{cls}/{cls}{i}.png"] = png_bytes((color[0] - 20 * i, color[1] + 7 * i, color[2]))
    return tree


def test_gdrive_folder_embedded_view(drive, cfg_factory):
    mount_gdrive_folder(drive, "FOLDER123456", _image_tree())
    report = run_audit("https://drive.google.com/drive/folders/FOLDER123456?usp=sharing", cfg_factory())
    assert {s.name: s.samples for s in report.dataset.splits} == {"train": 6, "val": 6}
    assert any("embedded folder view" in n for n in report.dataset.inferences)


def test_gdrive_folder_api_key(drive, cfg_factory, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test-key-777")
    mount_gdrive_folder(drive, "FOLDER123456", _image_tree(), api_key="AIza-test-key-777")
    report = run_audit("https://drive.google.com/drive/folders/FOLDER123456", cfg_factory())
    assert report.dataset.total_samples == 12
    assert "AIza-test-key-777" not in report.model_dump_json()


def test_gdrive_sheet_export(drive, cfg_factory):
    drive.add(f"/spreadsheets/d/{FID}/export", csv_bytes(tabular_table(50, 5)), content_type="text/csv")
    report = run_audit(f"https://docs.google.com/spreadsheets/d/{FID}/edit#gid=0", cfg_factory())
    assert report.dataset.total_samples == 50
