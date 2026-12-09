"""P5.2: cloud buckets through fsspec (contract tests on fsspec's in-memory filesystem; no network)."""

import io
import zipfile

import fsspec
import pytest

from datagate.connectors.remote import cloud_store
from datagate.core.engine import run_audit
from datagate.core.errors import UsageError
from datagate.core.models import AccessMode
from tests.support.fixtures import csv_bytes, parquet_bytes, png_bytes, tabular_table


@pytest.fixture
def bucket(monkeypatch):
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    fs.pseudo_dirs.clear()
    fs.pseudo_dirs.append("")
    seen = {}

    def fake(scheme, anon):
        seen["scheme"], seen["anon"] = scheme, anon
        return fs

    monkeypatch.setattr(cloud_store, "_filesystem", fake)
    fs.seen = seen
    yield fs
    fs.store.clear()


def test_s3_prefix_with_split_parquet(bucket, cfg_factory):
    train = tabular_table(6000, seed=1)
    bucket.pipe_file("/data/ds/train.parquet", parquet_bytes(train, row_group_size=1000))
    bucket.pipe_file("/data/ds/test.csv", csv_bytes(tabular_table(300, seed=2)))
    bucket.pipe_file("/data/other/ignored.csv", b"a,b\n1,2\n")
    report = run_audit("s3://data/ds", cfg_factory(remote={"max_samples": 2000, "anon": True}))
    meta = report.remote
    assert bucket.seen == {"scheme": "s3", "anon": True}
    assert meta.provider == "cloud" and meta.access_mode == AccessMode.RANGE_READ
    assert sorted(s.name for s in report.dataset.splits) == ["test", "train"]
    counts = {s.name: s.samples for s in report.dataset.splits}
    assert counts == {"train": 1000, "test": 300}  # the 2000 cap is split evenly; test has only 300 rows
    assert not meta.is_complete_scan
    assert 0 < meta.bytes_transferred < meta.total_remote_bytes


def test_gs_single_zip_object_full(bucket, cfg_factory):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for split in ("train", "val"):
            for c in range(2):
                for i in range(4):
                    zf.writestr(f"{split}/c{c}/{i}.png", png_bytes((c * 99, i * 30, 7)))
    bucket.pipe_file("/b/images.zip", buf.getvalue())
    report = run_audit("gs://b/images.zip", cfg_factory(remote={"mode": "full-stream"}))
    assert report.dataset.total_samples == 16 and report.remote.is_complete_scan
    assert bucket.seen["scheme"] == "gs"


def test_remote_files_glob_and_missing_prefix(bucket, cfg_factory):
    bucket.pipe_file("/b/x/train.csv", csv_bytes(tabular_table(50, seed=3)))
    bucket.pipe_file("/b/x/notes.md", b"# hi")
    report = run_audit("az://b/x", cfg_factory(remote={"files": ["*.csv"]}))
    assert report.dataset.total_samples == 50
    from datagate.core.errors import DatasetLayoutError

    with pytest.raises(DatasetLayoutError):
        run_audit("az://b/nothing-here", cfg_factory())


def test_missing_backend_gives_install_hint(monkeypatch, cfg_factory):
    monkeypatch.setattr(cloud_store.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(UsageError) as exc:
        run_audit("s3://bucket/key", cfg_factory())
    assert "datagate[cloud]" in (exc.value.hint or "")


def test_permission_error_maps_to_access_error(bucket, monkeypatch, cfg_factory):
    from datagate.core.errors import PrivateOrDeleted

    def deny(*a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(bucket, "isfile", deny)
    with pytest.raises(PrivateOrDeleted):
        run_audit("s3://secret/data", cfg_factory())


def test_inspect_only_on_bucket_reads_footers_only(bucket, cfg_factory):
    data = parquet_bytes(tabular_table(20_000, seed=4), row_group_size=2000)
    bucket.pipe_file("/b/p/train.parquet", data)
    report = run_audit("s3://b/p", cfg_factory(remote={"mode": "inspect-only"}))
    meta = report.remote
    assert meta.access_mode == AccessMode.INSPECT_ONLY and meta.samples_scanned == 0
    assert report.manifest is not None and report.manifest.total_rows == 20_000  # from the Parquet footer
    assert report.manifest.scan_plan is not None and report.manifest.scan_plan.estimated_seconds_bounded is not None
    assert meta.bytes_transferred <= 2 * 64 * 1024  # one footer read + one 64 KiB throughput probe, no data pages
