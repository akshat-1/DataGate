"""Phase 4 end to end: semantic leaks, shift, outliers and label noise through `run_audit` and the CLI.

Everything runs offline with the model-free hashing encoder, precomputed embeddings, or a fake fastembed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from datagate.cli.main import main
from datagate.config.loader import resolve_config
from datagate.core.engine import run_audit
from datagate.demo.leakage import make_text_leak
from datagate.demo.semantic import make_blobs, make_crop_leak, make_paraphrase_leak, make_topic_shift

HASHING = {"enabled": True, "encoder": "hashing"}


def audit(path: Path, **semantic):
    return run_audit(str(path), resolve_config(None, {"semantic": {**HASHING, **semantic}}, cwd=path))


def rules(report, *, min_sev: str = "INFO") -> set[str]:
    order = ["INFO", "WARN", "HIGH", "CRITICAL"]
    return {f.rule_code for f in report.findings if order.index(f.severity.value) >= order.index(min_sev)}


def test_paraphrases_caught_only_when_seeded(tmp_path):
    report = audit(make_paraphrase_leak(tmp_path / "bug"))
    f = next(f for f in report.findings if f.rule_code == "SEMANTIC_DUP_CROSS_SPLIT")
    assert f.affected_count == 8 and f.severity.value == "HIGH"
    assert {e.sample_id for e in f.evidence_samples} == {f"te-para{j}" for j in range(8)}
    assert all(e.related_split == "train" and "cosine" in (e.detail or "") for e in f.evidence_samples)
    assert "NEAR_DUP_TEXT_CROSS_SPLIT" not in rules(report)  # MinHash alone misses rewordings
    clean = audit(make_paraphrase_leak(tmp_path / "clean", buggy=False))
    assert not rules(clean, min_sev="WARN")


def test_heavy_crops_caught_with_thumbnails(tmp_path):
    report = audit(make_crop_leak(tmp_path / "bug"))
    f = next(f for f in report.findings if f.rule_code == "SEMANTIC_DUP_CROSS_SPLIT")
    assert f.affected_count == 6 and all("crop" in e.sample_id for e in f.evidence_samples)
    assert all(e.thumbnail and e.related_thumbnail for e in f.evidence_samples)
    assert "NEAR_DUP_IMAGE_CROSS_SPLIT" not in rules(report)
    assert not rules(audit(make_crop_leak(tmp_path / "clean", buggy=False)), min_sev="WARN")


def test_pairs_already_found_by_hash_rules_are_not_repeated(tmp_path):
    report = audit(make_text_leak(tmp_path / "t"))
    assert {"EXACT_DUP_CROSS_SPLIT", "NEAR_DUP_TEXT_CROSS_SPLIT"} <= rules(report)
    assert "SEMANTIC_DUP_CROSS_SPLIT" not in rules(report)


def test_cluster_and_covariate_shift(tmp_path):
    cluster = audit(make_topic_shift(tmp_path / "c"))
    f = next(f for f in cluster.findings if f.rule_code == "CLUSTER_SHIFT")
    assert f.affected_count >= 60 and f.details["clusters"][0]["train"] <= 2
    assert "COVARIATE_SHIFT" not in rules(cluster)  # a third shifted: AUC stays below the warn level
    full = audit(make_topic_shift(tmp_path / "f", novel_every=1))
    cov = next(f for f in full.findings if f.rule_code == "COVARIATE_SHIFT")
    assert cov.severity.value == "HIGH" and cov.details["auc"] > 0.95
    assert "EMBEDDING_OUTLIER" in rules(full)
    clean = audit(make_topic_shift(tmp_path / "ok", buggy=False))
    assert not rules(clean) & {"CLUSTER_SHIFT", "COVARIATE_SHIFT", "EMBEDDING_OUTLIER"}


def test_label_noise_precision_on_blobs(tmp_path):
    root, flipped = make_blobs(tmp_path / "b", spread=2.0)
    report = run_audit(str(root), resolve_config(None, {"semantic": {"label_noise": True}}, cwd=root))
    f = next(f for f in report.findings if f.rule_code == "SUSPECTED_LABEL_ERROR")
    ranked = [s["sample_id"] for s in f.details["suspects"]]
    k = len(flipped)
    assert len(set(ranked[:k]) & flipped) / k >= 0.6
    assert len(set(ranked[: int(1.5 * k)]) & flipped) / k >= 0.5
    assert f.details["suspects"][0]["suggested"] != f.details["suspects"][0]["given"]


def test_label_noise_skipped_when_labels_are_unpredictable(tmp_path):
    report = audit(make_paraphrase_leak(tmp_path / "p", buggy=False), label_noise=True)
    skip = [f for f in report.findings if f.rule_code == "SEMANTIC_SKIPPED"]
    assert "SUSPECTED_LABEL_ERROR" not in rules(report)
    assert any("not predictable" in f.summary for f in skip)


def test_bounded_sample_is_deterministic_and_marked(tmp_path):
    root = make_topic_shift(tmp_path / "s", novel_every=1)
    a = audit(root, max_train=60, max_eval=60)
    b = audit(root, max_train=60, max_eval=60)
    cov = [f for f in a.findings if f.rule_code == "COVARIATE_SHIFT"]
    assert cov and cov[0].confidence_basis.value == "bounded_estimate"
    strip = [f.model_dump(exclude={"details"}) for f in a.findings]
    assert strip == [f.model_dump(exclude={"details"}) for f in b.findings]


def test_precomputed_embeddings_by_sample_id(tmp_path):
    root = make_paraphrase_leak(tmp_path / "p", buggy=False, rows=90)
    ids, vecs = [], []
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        for line in (root / f"{split}.jsonl").read_text().splitlines():
            ids.append(json.loads(line)["id"])
            vecs.append(rng.standard_normal(16))
    vecs[ids.index("te0")] = vecs[ids.index("tr5")] + 0.01  # plant one semantic copy
    np.savez(tmp_path / "emb.npz", ids=np.array(ids), embeddings=np.array(vecs, dtype=np.float32))
    report = run_audit(str(root), resolve_config(None, {"semantic": {"embeddings": str(tmp_path / "emb.npz")}},
                                                 cwd=root))
    f = next(f for f in report.findings if f.rule_code == "SEMANTIC_DUP_CROSS_SPLIT")
    assert [(e.sample_id, e.related_sample_id) for e in f.evidence_samples] == [("te0", "tr5")]
    assert f.details["encoder"] == "precomputed" and f.details["cosine_min"] == 0.92
    np.savez(tmp_path / "other.npz", ids=np.array(["nope1", "nope2"]), embeddings=np.ones((2, 4), np.float32))
    report = run_audit(str(root), resolve_config(None, {"semantic": {"embeddings": str(tmp_path / "other.npz")}},
                                                 cwd=root))
    assert any(f.rule_code == "SEMANTIC_SKIPPED" and "missing" in f.summary for f in report.findings)


def test_cli_semantic_flags_and_label_suspects_csv(tmp_path):
    root, flipped = make_blobs(tmp_path / "b")
    out = tmp_path / "out" / "r.json"
    assert main(["audit", str(root), "--label-noise", "-q", "--out", str(out)]) == 0
    rows = list(csv.DictReader((tmp_path / "out" / "label_suspects.csv").open()))
    assert rows[0]["rank"] == "1" and len(rows) == len(flipped)
    assert len({r["sample_id"] for r in rows} & flipped) >= 0.9 * len(flipped)
    para = make_paraphrase_leak(tmp_path / "p")
    out2 = tmp_path / "p.json"
    assert main(["audit", str(para), "--semantic", "--encoder", "hashing", "-q", "--out", str(out2)]) == 0
    assert "SEMANTIC_DUP_CROSS_SPLIT" in {f["rule_code"] for f in json.loads(out2.read_text())["findings"]}
    assert main(["audit", str(para), "--encoder", "bogus", "-q"]) == 2
    assert main(["audit", str(para), "--embeddings", str(tmp_path / "missing.npz"), "-q"]) == 2


def test_missing_extras_exit_2_but_core_audit_works(tmp_path, monkeypatch, capsys):
    para = make_paraphrase_leak(tmp_path / "p")
    monkeypatch.setitem(sys.modules, "sklearn", None)
    assert main(["audit", str(para), "-q"]) == 0  # core checks are unaffected
    capsys.readouterr()
    assert main(["audit", str(para), "--semantic", "--encoder", "hashing"]) == 2
    assert "datagate[semantic]" in capsys.readouterr().err


def test_default_encoder_uses_fastembed(tmp_path, monkeypatch):
    import importlib.machinery
    import types

    from datagate.intelligence.encoders import HashingEncoder

    base = HashingEncoder()
    made: list[str] = []

    class TextEmbedding:
        def __init__(self, model_name, cache_dir=None, threads=None):
            made.append(model_name)

        def embed(self, texts, batch_size=64):
            yield from base.encode_texts(list(texts))

    mod = types.ModuleType("fastembed")
    mod.__spec__ = importlib.machinery.ModuleSpec("fastembed", None)
    mod.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", mod)
    root = make_paraphrase_leak(tmp_path / "p")
    report = run_audit(str(root), resolve_config(None, {"semantic": {"enabled": True,
                                                                     "model_cache_dir": str(tmp_path)},
                                                        "thresholds": {"semantic_text_cosine": 0.65}}, cwd=root))
    assert made == ["BAAI/bge-small-en-v1.5"]
    assert "SEMANTIC_DUP_CROSS_SPLIT" in rules(report)


@pytest.mark.perf
def test_semantic_scale_text(tmp_path):
    from datagate.demo.leakage import _jsonl, paragraph, vocabulary

    rng = np.random.RandomState(0)
    v = vocabulary(0)
    _jsonl(tmp_path / "train.jsonl", [{"text": paragraph(rng, v, int(rng.randint(30, 80))), "label": i % 3}
                                      for i in range(8000)])
    _jsonl(tmp_path / "test.jsonl", [{"text": paragraph(rng, v, int(rng.randint(30, 80))), "label": i % 3}
                                     for i in range(2000)])
    report = audit(tmp_path, label_noise=True)
    assert report.perf["total_seconds"] < 60
    assert not rules(report, min_sev="WARN")


@pytest.mark.live
def test_real_fastembed_model_catches_reworded_sentence(tmp_path):
    """Opt-in (`-m live`, needs `datagate[semantic]` and network for the first model download)."""
    pytest.importorskip("fastembed")
    from datagate.demo.leakage import _jsonl

    topics = ["the central bank raised interest rates to slow inflation", "a new species of frog was found in Peru",
              "the football club signed a young striker from Brazil", "heavy rain flooded several streets downtown",
              "researchers trained a robot to fold laundry", "the museum reopened after a long renovation"]
    train = [{"text": f"Yesterday {t}, according to officials who spoke to reporters on Monday.", "label": i % 2}
             for i, t in enumerate(topics * 10)]
    test = [{"text": "According to officials speaking to journalists on Monday, the central bank increased interest "
                     "rates yesterday to slow down inflation.", "label": 0}]
    test += [{"text": f"An unrelated note about {w} gardening tools and soil.", "label": 1} for w in ("spring", "winter")]
    _jsonl(tmp_path / "train.jsonl", train)
    _jsonl(tmp_path / "test.jsonl", test)
    report = run_audit(str(tmp_path), resolve_config(None, {"semantic": {"enabled": True}}, cwd=tmp_path))
    f = next(f for f in report.findings if f.rule_code == "SEMANTIC_DUP_CROSS_SPLIT")
    assert f.affected_count == 1
