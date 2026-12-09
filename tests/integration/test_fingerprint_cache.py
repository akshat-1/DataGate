"""P5.3: fingerprint cache — reuse for unchanged sources, UPSTREAM_DRIFT for changed remote data."""

import os
import sqlite3

import pytest

from datagate.cli.main import main
from datagate.core.engine import run_audit
from datagate.remediation.fingerprint_cache import DB_NAME, FingerprintCache
from tests.support.fixtures import csv_bytes, tabular_table


def _rules(report):
    return {f.rule_code for f in report.findings}


def _csv(seed: int, n: int = 300) -> bytes:
    return csv_bytes(tabular_table(n, seed=seed))


def _changed_csv(seed: int = 1, n: int = 300, rows: int = 40) -> bytes:
    """Same sample ids as `_csv(seed)`, with feature x1 rewritten in the first `rows` rows."""
    import pyarrow as pa

    table = tabular_table(n, seed=seed)
    x1 = table.column("x1").to_pylist()
    x1[:rows] = [v + 1000.0 for v in x1[:rows]]
    return csv_bytes(table.set_column(table.column_names.index("x1"), "x1", pa.array(x1)))


def _write_local(root, seed=1):
    root.mkdir(exist_ok=True)
    (root / "train.csv").write_bytes(_csv(seed))
    (root / "test.csv").write_bytes(_csv(seed + 100, 100))


def test_local_unchanged_source_reuses_report(tmp_path, cfg_factory):
    data, cache = tmp_path / "ds", tmp_path / "cache"
    _write_local(data)
    first = run_audit(str(data), cfg_factory(cache={"dir": str(cache)}))
    assert "cache_hit" not in first.perf
    second = run_audit(str(data), cfg_factory(cache={"dir": str(cache)}))
    assert second.perf["cache_hit"] == 1.0
    assert any("fingerprint cache" in n for n in second.dataset.inferences)
    assert [f.finding_id for f in second.findings] == [f.finding_id for f in first.findings]
    assert second.exit_code == first.exit_code

    # a different configuration is a different cache entry
    other = run_audit(str(data), cfg_factory(cache={"dir": str(cache)}, preset="strict"))
    assert "cache_hit" not in other.perf

    # touching a file invalidates the entry; local edits never raise UPSTREAM_DRIFT
    path = data / "train.csv"
    path.write_bytes(_csv(7))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    third = run_audit(str(data), cfg_factory(cache={"dir": str(cache)}))
    assert "cache_hit" not in third.perf and "UPSTREAM_DRIFT" not in _rules(third)


def test_cache_disabled_by_flag_and_absent_by_default(tmp_path, cfg_factory):
    data, cache = tmp_path / "ds", tmp_path / "cache"
    _write_local(data)
    run_audit(str(data), cfg_factory())
    assert not cache.exists()
    run_audit(str(data), cfg_factory(cache={"dir": str(cache), "enabled": False}))
    assert not cache.exists()


def test_remote_etag_reuse_reads_no_samples(server, cfg_factory, tmp_path):
    cache = str(tmp_path / "cache")
    url = server.add("/c/train.csv", _csv(1), headers={"ETag": '"v1"'})
    run_audit(url, cfg_factory(cache={"dir": cache}))
    before = server.data_bytes()
    again = run_audit(url, cfg_factory(cache={"dir": cache}))
    assert again.perf["cache_hit"] == 1.0
    assert server.data_bytes() - before <= 1  # only the 1-byte Range probe


def test_remote_change_behind_same_url_is_upstream_drift(server, cfg_factory, tmp_path):
    cache = str(tmp_path / "cache")
    url = server.add("/c/train.csv", _csv(1), headers={"ETag": '"v1"'})
    run_audit(url, cfg_factory(cache={"dir": cache}))
    server.add("/c/train.csv", _changed_csv(), headers={"ETag": '"v2"'})
    report = run_audit(url, cfg_factory(cache={"dir": cache}))
    drift = [f for f in report.findings if f.rule_code == "UPSTREAM_DRIFT"]
    assert drift and drift[0].severity.value == "WARN"
    assert drift[0].details["changed_files"] == ["train.csv"]
    assert drift[0].details["samples_changed"] == 40 and drift[0].details["samples_compared"] == 300
    assert drift[0].evidence_samples


def test_weak_validators_rescan_and_detect_content_drift(server, cfg_factory, tmp_path):
    cache = str(tmp_path / "cache")
    url = server.add("/w/train.csv", _csv(1))  # no ETag / Last-Modified: never reused
    run_audit(url, cfg_factory(cache={"dir": cache}))
    same = run_audit(url, cfg_factory(cache={"dir": cache}))
    assert "cache_hit" not in same.perf and "UPSTREAM_DRIFT" not in _rules(same)
    server.add("/w/train.csv", _changed_csv())
    changed = run_audit(url, cfg_factory(cache={"dir": cache}))
    drift = [f for f in changed.findings if f.rule_code == "UPSTREAM_DRIFT"]
    assert drift and drift[0].details["samples_changed"] == 40


def test_cache_stores_no_raw_text(tmp_path, cfg_factory):
    data, cache = tmp_path / "ds", tmp_path / "cache"
    data.mkdir()
    (data / "train.jsonl").write_text("".join(f'{{"text": "secret sentence number {i} about cats", "label": {i % 2}}}\n'
                                              for i in range(50)))
    run_audit(str(data), cfg_factory(cache={"dir": str(cache)}))
    db = sqlite3.connect(cache / DB_NAME)
    rows = db.execute("SELECT * FROM samples").fetchall()
    db.close()
    assert len(rows) == 50
    assert not any("secret sentence" in str(v) for row in rows for v in row)


def test_size_cap_evicts_least_recently_used(tmp_path):
    from datagate.remediation.fingerprint_cache import Validators

    cache = FingerprintCache(tmp_path / "c", max_mb=0.05)  # ~52 KB
    v = Validators({"a": "size=1;mtime=1"}, strong=True)
    for i in range(5):
        cache.save(f"src{i}", "cfg", v, "x" * 20_000, [(f"s{j}", j, None) for j in range(10)])
    info = cache.info()
    assert info["sources"] < 5 and "src4" in {e["source"] for e in info["entries"]}
    cache.close()


def test_cache_cli_info_and_clear(tmp_path, cfg_factory, capsys):
    data, cache = tmp_path / "ds", tmp_path / "cache"
    _write_local(data)
    assert main(["audit", str(data), "--cache-dir", str(cache), "-q"]) in (0, 1)
    assert main(["cache", "info", "--cache-dir", str(cache)]) == 0
    assert "1 source(s)" in capsys.readouterr().out
    assert main(["cache", "clear", "--cache-dir", str(cache)]) == 0
    with FingerprintCache(cache) as fc:
        assert fc.info()["sources"] == 0
    assert main(["cache", "info", "--cache-dir", str(tmp_path / "nope")]) == 2


def test_pinned_revision_drift_is_high():
    from datagate.remediation.fingerprint_cache import DriftSummary, drift_finding

    d = DriftSummary(changed=["data/train.parquet"], added=[], removed=[], previous_scan=0.0,
                     content_changed=[], content_compared=0)
    f = drift_finding(d, pinned=True, max_evidence=5)
    assert f.severity.value == "HIGH" and "pins a commit" in f.summary


@pytest.mark.parametrize("env", [True])
def test_env_var_enables_cache(tmp_path, cfg_factory, monkeypatch, env):
    data, cache = tmp_path / "ds", tmp_path / "envcache"
    _write_local(data)
    monkeypatch.setenv("DATAGATE_CACHE_DIR", str(cache))
    run_audit(str(data), cfg_factory())
    assert (cache / DB_NAME).exists()
