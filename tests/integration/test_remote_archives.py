"""Phase 5.1: stratified sampling inside remote archives with Range reads (ZIP central directory, plain TAR index)."""

import io
import tarfile
import zipfile

import numpy as np
from PIL import Image

from datagate.core.engine import run_audit
from datagate.core.models import AccessMode


def _jpeg(rng: np.random.Generator, side: int = 96) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (side, side, 3), dtype=np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _class_sorted_zip(classes: int = 10, per_class: int = 200) -> bytes:
    rng = np.random.default_rng(0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for c in range(classes):
            for i in range(per_class):
                zf.writestr(f"ds/train/class{c:02d}/img_{i:04d}.jpg", _jpeg(rng))
    return buf.getvalue()


def _class_sorted_tar(classes: int = 6, per_class: int = 40) -> bytes:
    rng = np.random.default_rng(1)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for c in range(classes):
            for i in range(per_class):
                data = _jpeg(rng, 48)
                info = tarfile.TarInfo(f"train/class{c}/img_{i:03d}.jpg")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _labels(report) -> set[str]:
    return set(report.dataset.splits[0].label_counts)


def test_remote_zip_stratified_pick_reads_little(server, cfg_factory):
    data = _class_sorted_zip()
    url = server.add("/big.zip", data)
    report = run_audit(url, cfg_factory(remote={"max_samples": 100}))
    meta = report.remote
    assert meta.samples_scanned == 100
    assert _labels(report) == {f"class{c:02d}" for c in range(10)}  # every class, though the zip is class-sorted
    assert meta.bytes_transferred == server.data_bytes()
    assert meta.bytes_transferred / len(data) < 0.15
    assert not [f for f in report.findings if f.rule_code == "REMOTE_SAMPLING_SKEW"]
    assert len(server.log) < 100  # fewer requests than samples: nearby members share coalesced Range reads


def test_remote_plain_tar_is_indexed_not_streamed(server, cfg_factory):
    data = _class_sorted_tar()
    url = server.add("/sorted.tar", data)
    report = run_audit(url, cfg_factory(remote={"max_samples": 30}))
    meta = report.remote
    assert meta.access_mode == AccessMode.RANGE_READ
    assert _labels(report) == {f"class{c}" for c in range(6)}
    assert not [f for f in report.findings if f.rule_code == "REMOTE_SAMPLING_SKEW"]
    assert meta.bytes_transferred < len(data) / 2


def test_remote_tar_without_range_falls_back_to_stream(server, cfg_factory):
    url = server.add("/sorted.tar", _class_sorted_tar(), range_ok=False)
    report = run_audit(url, cfg_factory(remote={"max_samples": 30}))
    assert report.remote.access_mode == AccessMode.STREAM
    assert [f for f in report.findings if f.rule_code == "REMOTE_SAMPLING_SKEW"]


def test_bounded_sample_is_deterministic(server, cfg_factory):
    url = server.add("/big.zip", _class_sorted_zip(classes=4, per_class=50))

    def run():
        r = run_audit(url, cfg_factory(remote={"max_samples": 20}))
        return r.dataset.splits[0].label_counts, sorted(f.finding_id for f in r.findings)

    assert run() == run()


def test_archive_split_from_archive_name(tmp_path, cfg_factory):
    rng = np.random.default_rng(2)
    for split in ("train", "test"):
        with zipfile.ZipFile(tmp_path / f"{split}.zip", "w") as zf:
            for c in range(2):
                for i in range(5):
                    zf.writestr(f"class{c}/img_{i}.jpg", _jpeg(rng, 32))
    report = run_audit(str(tmp_path), cfg_factory())
    assert sorted(s.name for s in report.dataset.splits) == ["test", "train"]
