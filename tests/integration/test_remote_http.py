"""Phase 1 exit gate: remote audits against a local mock HTTP server (caps, inspect-only, badges, cleanup)."""

import gzip

import pytest

from datagate.core.engine import run_audit
from datagate.core.models import AccessMode, CoverageBadge
from tests.support.fixtures import (
    csv_bytes,
    image_targz,
    image_zip,
    jsonl_bytes,
    parquet_bytes,
    tabular_table,
    zip_bomb_bytes,
)

MB = 1024 * 1024


@pytest.fixture
def table():
    return tabular_table(30_000, seed=1)


def test_parquet_range_read_honours_max_samples(server, cfg_factory, table):
    data = parquet_bytes(table, row_group_size=2000)
    url = server.add("/d/train.parquet", data)
    report = run_audit(url, cfg_factory(remote={"max_samples": 5000}))
    meta = report.remote
    assert meta.samples_scanned == 5000 and report.dataset.total_samples == 5000
    assert meta.access_mode == AccessMode.RANGE_READ
    assert meta.coverage_badge == CoverageBadge.BOUNDED and not meta.is_complete_scan
    assert meta.bytes_transferred == server.data_bytes()  # every byte that left the server was counted
    assert meta.bytes_transferred < len(data) / 2
    assert all(f.confidence_basis.value == "bounded_estimate" for f in report.findings
               if f.category.value != "remote_coverage")
    assert "REMOTE_BOUNDED_SCAN" in {f.rule_code for f in report.findings}


def test_csv_stream_honours_max_download_mb(server, cfg_factory, table):
    data = csv_bytes(table)
    url = server.add("/d/train.csv", data, range_ok=False)
    cap = 0.25
    report = run_audit(url, cfg_factory(remote={"max_download_mb": cap}))
    meta = report.remote
    assert meta.bytes_transferred <= cap * MB
    assert meta.coverage_badge == CoverageBadge.BOUNDED and meta.access_mode == AccessMode.STREAM
    assert 0 < meta.samples_scanned < 30_000
    assert "REMOTE_RANGE_UNSUPPORTED" in {f.rule_code for f in report.findings}


def test_full_stream_is_exact(server, cfg_factory, table):
    url = server.add("/d/train.jsonl.gz", gzip.compress(jsonl_bytes(table)), range_ok=False)
    report = run_audit(url, cfg_factory(remote={"mode": "full-stream"}))
    assert report.remote.is_complete_scan and report.remote.coverage_badge == CoverageBadge.FULL
    assert report.dataset.total_samples == 30_000
    assert all(f.confidence_basis.value == "exact_observed" for f in report.findings)


def test_inspect_only_reads_metadata_only(server, cfg_factory):
    big = tabular_table(200_000, seed=2)
    data = parquet_bytes(big, row_group_size=20_000)
    url = server.add("/d/train.parquet", data)
    report = run_audit(url, cfg_factory(remote={"mode": "inspect-only"}))
    assert report.coverage_badge == CoverageBadge.METADATA and report.dataset.total_samples == 0
    assert report.manifest.total_rows == 200_000 and report.manifest.files[0].row_groups == 10
    assert report.manifest.scan_plan.estimated_seconds_full is not None
    assert report.remote.bytes_transferred < 0.1 * len(data)
    assert report.exit_code == 0


def test_remote_zip_via_range_and_staged(server, cfg_factory):
    data = image_zip(classes=3, per_class=4)
    ranged = run_audit(server.add("/a/imgs.zip", data), cfg_factory())
    assert ranged.remote.access_mode == AccessMode.RANGE_READ and ranged.dataset.total_samples == 24
    staged = run_audit(server.add("/b/imgs.zip", data, range_ok=False), cfg_factory())
    assert staged.remote.access_mode == AccessMode.BOUNDED_TEMP and staged.dataset.total_samples == 24
    assert {s.name for s in staged.dataset.splits} == {"train", "val"}


def test_range_less_too_large_fails_clearly(server, cfg_factory):
    data = image_zip(classes=4, per_class=30)
    url = server.add("/c/imgs.zip", data, range_ok=False)
    from datagate.core.errors import RangeUnsupportedAndTooLarge

    with pytest.raises(RangeUnsupportedAndTooLarge, match="Range"):
        run_audit(url, cfg_factory(remote={"max_download_mb": len(data) / MB / 3}))


def test_remote_targz_stream(server, cfg_factory):
    report = run_audit(server.add("/d/imgs.tar.gz", image_targz(), range_ok=False), cfg_factory())
    assert report.dataset.total_samples == 16 and report.remote.is_complete_scan
    assert {s.name: s.label_counts for s in report.dataset.splits}["train"] == {"class0": 4, "class1": 4}


def test_remote_zip_bomb_member_blocked(server, cfg_factory):
    report = run_audit(server.add("/d/bomb.zip", zip_bomb_bytes(20)), cfg_factory())
    assert "OVERSIZED_MEMBER" in {f.rule_code for f in report.findings}


def test_http_errors_map_to_exit_3(server, cfg_factory):
    from datagate.cli.main import main

    server.add("/x/private.csv", b"no", status=403)
    server.add("/x/missing.csv", b"no", status=404)
    server.add("/x/limited.csv", b"no", status=429)
    for path in ("/x/private.csv", "/x/missing.csv", "/x/limited.csv"):
        assert main(["audit", server.url(path), "-q"]) == 3


def test_secret_query_tokens_never_reach_reports(server, cfg_factory, table, tmp_path):
    from datagate.cli.main import main

    server.add("/d/train.csv", csv_bytes(table.slice(0, 100)))
    url = server.url("/d/train.csv") + "?token=SUPERSECRET123&sig=abc"
    out = tmp_path / "r"
    assert main(["audit", url, "-q", "--out", str(out / "r.json"), "--out", str(out / "r.html"),
                 "--out", str(out / "r.sarif")]) == 0
    for f in out.iterdir():
        assert "SUPERSECRET123" not in f.read_text()


def _sorted_image_targz(classes: int = 3, per_class: int = 40) -> bytes:
    import io
    import tarfile

    from tests.support.fixtures import png_bytes

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for c in range(classes):
            for i in range(per_class):
                data = png_bytes((c * 60, i * 5 % 255, 100))
                info = tarfile.TarInfo(f"train/class{c}/img{i:03d}.png")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_bounded_scan_of_class_sorted_archive_warns_about_skew(server, cfg_factory):
    url = server.add("/sorted.tar.gz", _sorted_image_targz())
    report = run_audit(url, cfg_factory(remote={"max_samples": 30}))
    skew = [f for f in report.findings if f.rule_code == "REMOTE_SAMPLING_SKEW"]
    assert skew and "same label" in skew[0].summary
    full = run_audit(url, cfg_factory(remote={"mode": "full-stream"}))
    assert not [f for f in full.findings if f.rule_code == "REMOTE_SAMPLING_SKEW"]
