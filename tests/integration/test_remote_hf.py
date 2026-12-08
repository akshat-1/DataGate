import pytest

from datagate.core.engine import run_audit
from datagate.core.errors import GatedRepo
from tests.support.fake_hosts import mount_hf_dataset
from tests.support.fixtures import jsonl_bytes, parquet_bytes, tabular_table


@pytest.fixture
def hf(server, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", server.base)
    return server


def test_hf_parquet_splits_and_pagination(hf, cfg_factory):
    files = {
        "data/train-00000-of-00002.parquet": parquet_bytes(tabular_table(3000, 1), 1000),
        "data/train-00001-of-00002.parquet": parquet_bytes(tabular_table(3000, 2), 1000),
        "data/test-00000-of-00001.parquet": parquet_bytes(tabular_table(1000, 3), 1000),
    }
    mount_hf_dataset(hf, "org/ds", files, page_size=2)
    report = run_audit("hf://datasets/org/ds", cfg_factory(remote={"max_samples": 2000}))
    splits = {s.name: s.samples for s in report.dataset.splits}
    assert splits == {"train": 1000, "test": 1000}  # bounded scan reaches every split
    assert report.remote.provider == "huggingface" and not report.remote.is_complete_scan


def test_hf_full_scan_with_jsonl(hf, cfg_factory):
    mount_hf_dataset(hf, "org/txt", {"train.jsonl": jsonl_bytes(tabular_table(500, 4)),
                                     "validation.jsonl": jsonl_bytes(tabular_table(100, 5))})
    report = run_audit("https://huggingface.co/datasets/org/txt", cfg_factory())  # routed via HF_ENDPOINT
    assert report.remote.is_complete_scan
    assert {s.name: s.samples for s in report.dataset.splits} == {"train": 500, "val": 100}


def test_hf_inspect_only(hf, cfg_factory):
    mount_hf_dataset(hf, "org/big", {"data/train.parquet": parquet_bytes(tabular_table(40_000, 1), 5000)})
    report = run_audit("hf://datasets/org/big", cfg_factory(remote={"mode": "inspect-only"}))
    assert report.manifest.total_rows == 40_000 and report.dataset.total_samples == 0


def test_hf_gated_without_token_gives_actionable_error(hf, cfg_factory):
    mount_hf_dataset(hf, "org/gated", {"train.csv": b"a,label\n1,x\n"}, gated=True)
    with pytest.raises(GatedRepo) as info:
        run_audit("hf://datasets/org/gated", cfg_factory())
    assert "HF_TOKEN" in info.value.hint


def test_hf_token_sent_only_to_hf_and_never_reported(hf, cfg_factory, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_testtoken_abcdef123456")
    mount_hf_dataset(hf, "org/priv", {"train.csv": b"a,label\n1,x\n2,y\n"})
    report = run_audit("hf://datasets/org/priv", cfg_factory())
    api = [r for r in hf.log if r.path.startswith("/api/")]
    assert api and all(r.headers.get("authorization") == "Bearer hf_testtoken_abcdef123456" for r in api)
    assert "hf_testtoken" not in report.model_dump_json()


def test_hf_remote_files_filter(hf, cfg_factory):
    mount_hf_dataset(hf, "org/multi", {"a/train.csv": b"x,label\n1,a\n", "b/train.csv": b"x,label\n1,a\n2,b\n"})
    report = run_audit("hf://datasets/org/multi", cfg_factory(remote={"files": ["b/*"]}))
    assert report.dataset.total_samples == 2


def test_hf_streamed_leakage_is_marked_estimated_when_bounded(hf, cfg_factory):
    import json

    import numpy as np

    from datagate.demo.leakage import paragraph, vocabulary

    rng = np.random.RandomState(0)
    vocab = vocabulary()
    train = [{"text": paragraph(rng, vocab, 60), "label": i % 2} for i in range(300)]
    test = [{"text": paragraph(rng, vocab, 60), "label": i % 2} for i in range(60)]
    test[3] = dict(train[10])
    files = {name: "".join(json.dumps(r) + "\n" for r in rows).encode()
             for name, rows in (("train.jsonl", train), ("test.jsonl", test))}
    mount_hf_dataset(hf, "org/leaky", files)
    full = run_audit("hf://datasets/org/leaky", cfg_factory())
    dup = next(f for f in full.findings if f.rule_code == "EXACT_DUP_CROSS_SPLIT")
    assert dup.confidence_basis.value == "exact_observed"
    bounded = run_audit("hf://datasets/org/leaky", cfg_factory(remote={"max_samples": 200}))
    dup = next(f for f in bounded.findings if f.rule_code == "EXACT_DUP_CROSS_SPLIT")
    assert dup.confidence_basis.value == "bounded_estimate"
