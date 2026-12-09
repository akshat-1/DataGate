"""Phase 5.1: stratified sampling inside remote archives with Range reads (ZIP central directory, plain TAR index)."""

import io
import sys
import tarfile
import zipfile

import numpy as np
from PIL import Image

from datagate.core.engine import run_audit
from datagate.core.models import AccessMode, CoverageBadge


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


def _shard(label: int, rows: int = 5000) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(label)
    table = pa.table({"x": rng.normal(size=rows), "z": rng.normal(size=rows), "label": [f"s{label}"] * rows})
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=500)
    return buf.getvalue()


def test_bounded_multi_parquet_spreads_over_all_shards(tmp_path, cfg_factory):
    for k in range(4):
        (tmp_path / f"train-{k:05d}-of-00004.parquet").write_bytes(_shard(k))
    report = run_audit(str(tmp_path), cfg_factory(remote={"max_samples": 4000}))
    split = report.dataset.splits[0]
    assert split.samples <= 4000
    assert set(split.label_counts) == {"s0", "s1", "s2", "s3"}
    assert any("evenly spaced" in n for n in report.dataset.inferences)


def test_plan_row_groups_spreads_and_covers_quota():
    from datagate.connectors.readers import plan_row_groups

    groups = [(f"f{f}", rg, 100) for f in range(4) for rg in range(10)]
    plan = plan_row_groups(groups, 800)
    assert set(plan) == {"f0", "f1", "f2", "f3"}
    assert sum(len(v) for v in plan.values()) == 8
    assert plan_row_groups(groups, 10_000) == {f"f{f}": list(range(10)) for f in range(4)}


def _wds_shard(shard: int, label: str, n: int = 20) -> bytes:
    rng = np.random.default_rng(100 + shard)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for i in range(n):
            key = f"{shard:04d}{i:04d}"
            for ext, data in (("jpg", _jpeg(rng, 32)), ("cls", label.encode())):
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_webdataset_shards_spread_and_join_labels(server, cfg_factory):
    for s in range(8):
        server.add(f"/wds/train-{s:04d}.tar", _wds_shard(s, f"c{s // 2}"))  # labels sorted across shards
    url = server.url("/wds/train-{0000..0007}.tar")
    report = run_audit(url, cfg_factory(remote={"max_samples": 80}))
    split = report.dataset.splits[0]
    assert split.samples == 80
    assert set(split.label_counts) == {"c0", "c1", "c2", "c3"}  # shards 0,4,2,6 -> every class
    assert report.remote.files_total == 8 and report.remote.files_scanned == 4
    assert not report.remote.is_complete_scan

    full = run_audit(url, cfg_factory(remote={"mode": "full-stream"}))
    assert full.dataset.total_samples == 160 and full.remote.is_complete_scan


def test_brace_expansion_and_spread_order():
    from datagate.connectors.remote.webdataset import expand_braces, has_braces, sample_key, spread_order

    assert expand_braces("http://h/s-{00..02}.tar") == ["http://h/s-00.tar", "http://h/s-01.tar", "http://h/s-02.tar"]
    assert expand_braces("http://h/{train,val}-{1..2}.tar") == [
        "http://h/train-1.tar", "http://h/train-2.tar", "http://h/val-1.tar", "http://h/val-2.tar"]
    assert has_braces("http://h/s-%7B0..3%7D.tar") and not has_braces("http://h/a{b}.tar")
    assert spread_order(8) == [0, 4, 2, 6, 1, 5, 3, 7]
    assert sorted(spread_order(5)) == list(range(5))
    assert sample_key("d/0001.seg.png") == ("d/0001", "seg.png")


def test_local_plain_tar_is_indexed(tmp_path, cfg_factory):
    path = tmp_path / "data.tar"
    path.write_bytes(_class_sorted_tar(classes=4, per_class=30))
    report = run_audit(str(path), cfg_factory(remote={"max_samples": 20}))
    assert set(report.dataset.splits[0].label_counts) == {f"class{c}" for c in range(4)}


def test_planned_parquet_scan_is_never_reported_complete(tmp_path, cfg_factory):
    # per-split quotas (1000 each) leave budget unused, so only the planner knows train was not fully read
    (tmp_path / "train.parquet").write_bytes(_shard(0, rows=5000))  # 10 row groups of 500 -> exactly 2 picked
    (tmp_path / "test.parquet").write_bytes(_shard(1, rows=200))
    report = run_audit(str(tmp_path), cfg_factory(remote={"max_samples": 2000}))
    assert {s.name: s.samples for s in report.dataset.splits} == {"train": 1000, "test": 200}
    assert report.coverage_badge == CoverageBadge.LOCAL_BOUNDED


def test_tar_members_read_concurrently_over_range(server):
    """Feature extraction decodes payloads on a thread pool; members of one remote tar must not interleave."""
    from concurrent.futures import ThreadPoolExecutor

    from datagate.connectors.filetree import TarIndexTree, TreeInfo
    from datagate.connectors.remote.budget import Budget
    from datagate.connectors.remote.http_client import HttpClient
    from datagate.connectors.remote.remote_file import RemoteFile

    rng = np.random.RandomState(3)
    members = {f"m{i:03d}.bin": rng.bytes(int(rng.randint(1_000, 40_000))) for i in range(60)}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, body in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
    data = buf.getvalue()
    url = server.add("/members.tar", data)
    budget = Budget()
    with HttpClient(budget) as client:
        rf = RemoteFile(client, url, len(data), min_fetch=4096, cache_bytes=64 * 1024)  # tiny cache: evictions
        tree = TarIndexTree(rf, budget, TreeInfo("http", url, True))

        def read(name):
            with tree.open(name) as fh:
                return name, fh.read()

        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # switch threads constantly so a seek/read race would show up
        try:
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(read, list(members) * 4))
        finally:
            sys.setswitchinterval(old)
    assert all(body == members[name] for name, body in results)
