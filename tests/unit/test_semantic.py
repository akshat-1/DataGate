"""Semantic layer building blocks: kNN, sampling, encoders, shift, label noise, tabular features."""

from __future__ import annotations

import importlib.machinery
import sys
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from datagate.core.errors import UsageError
from datagate.intelligence.encoders import FastEmbedEncoder, HashingEncoder, PrecomputedEncoder, l2_normalize
from datagate.intelligence.knn import topk_cosine
from datagate.intelligence.label_noise import balanced_accuracy, find_suspects, min_useful_accuracy
from datagate.intelligence.sampler import BottomK, Item
from datagate.intelligence.shift import cluster_shift, domain_auc, project
from datagate.intelligence.tabular import feature_matrix


def test_topk_matches_brute_force_and_excludes_self():
    rng = np.random.default_rng(0)
    A = l2_normalize(rng.standard_normal((200, 12)))
    B = l2_normalize(rng.standard_normal((300, 12)))
    M = A @ B.T
    for k in (1, 3, 7):
        sims, idx = topk_cosine(A, B, k, block=64)
        assert np.allclose(sims, -np.sort(-M, axis=1)[:, :k], atol=1e-5)
        assert np.allclose(np.take_along_axis(M, idx, axis=1), sims, atol=1e-6)
    self_idx = np.arange(50)
    sims, idx = topk_cosine(B[:50], B, 2, self_idx=self_idx)
    assert not np.any(idx == self_idx[:, None]) and np.all(sims < 0.9999)
    assert topk_cosine(A[:0], B, 3)[0].shape == (0, 3)


def test_bottom_k_is_order_independent_and_bounded():
    pri = {f"s{i}": (i * 7919) % 1000 for i in range(1000)}

    def run(order):
        bk = BottomK(50)
        for g, sid in enumerate(order):
            bk.seen += 1
            if bk.wants(pri[sid]):
                bk.add(pri[sid], Item(gidx=g, sample_id=sid, label=None, snippet=None))
        return bk

    a, b = run(list(pri)), run(list(reversed(list(pri))))
    assert {it.sample_id for it in a.items()} == {it.sample_id for it in b.items()}
    assert len(a.items()) == 50 and not a.complete
    assert {it.sample_id for it in a.items()} == {s for s, p in pri.items() if p < 50}
    small = BottomK(10)
    small.seen = 5
    assert small.complete


def test_hashing_encoder_paraphrase_vs_unrelated():
    enc = HashingEncoder()
    texts = ["The quick brown fox jumps over the lazy dog near the river bank today",
             "Near the river bank today the lazy dog is jumped over by a quick brown fox",
             "Quarterly revenue grew because enterprise customers renewed their contracts early"]
    v = enc.encode_texts(texts)
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert v[0] @ v[1] > enc.text_threshold > v[0] @ v[2]
    assert np.array_equal(v, HashingEncoder().encode_texts(texts))  # deterministic across instances
    img = Image.new("RGB", (40, 40), (200, 30, 30))
    other = Image.new("RGB", (40, 40), (20, 30, 220))
    iv = enc.encode_images([img, img.crop((5, 5, 30, 30)), other])
    assert iv[0] @ iv[1] > 0.99 and iv[0] @ iv[2] < 0.5


def test_precomputed_encoder_formats(tmp_path):
    ids = ["a", "b"]
    emb = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    np.savez(tmp_path / "e.npz", ids=np.array(ids), embeddings=emb)
    enc = PrecomputedEncoder(str(tmp_path / "e.npz"))
    assert np.allclose(enc.lookup("a"), [0.6, 0.8]) and enc.lookup("zzz") is None
    pq.write_table(pa.table({"sample_id": ids, "embedding": [[1.0, 1.0], [0.0, 2.0]]}), tmp_path / "e.parquet")
    assert np.allclose(PrecomputedEncoder(str(tmp_path / "e.parquet")).lookup("b"), [0.0, 1.0])
    np.savez(tmp_path / "bad.npz", ids=np.array(["a", "a"]), embeddings=emb)
    for bad in ("bad.npz", "missing.npz", "e.csv"):
        (tmp_path / "e.csv").write_text("x")
        with pytest.raises(UsageError):
            PrecomputedEncoder(str(tmp_path / bad))


@pytest.fixture
def fake_fastembed(monkeypatch):
    """A stand-in `fastembed` module (no downloads): records constructor args, embeds via the hashing encoder."""
    calls: dict[str, object] = {}
    base = HashingEncoder()

    class TextEmbedding:
        def __init__(self, model_name, cache_dir=None, threads=None):
            calls["text"] = (model_name, cache_dir)

        def embed(self, texts, batch_size=64):
            yield from base.encode_texts(list(texts)) * 3.0  # unnormalized on purpose

    class ImageEmbedding:
        def __init__(self, model_name, cache_dir=None, threads=None):
            calls["image"] = (model_name, cache_dir)

        def embed(self, images, batch_size=32):
            yield from base.encode_images(list(images))

    mod = types.ModuleType("fastembed")
    mod.__spec__ = importlib.machinery.ModuleSpec("fastembed", None)
    mod.TextEmbedding, mod.ImageEmbedding = TextEmbedding, ImageEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", mod)
    return calls


def test_fastembed_adapter(fake_fastembed, tmp_path):
    enc = FastEmbedEncoder("BAAI/bge-small-en-v1.5", "Qdrant/clip-ViT-B-32-vision", str(tmp_path))
    v = enc.encode_texts(["hello world", "another text"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert fake_fastembed["text"] == ("BAAI/bge-small-en-v1.5", str(tmp_path))
    assert enc.encode_images([Image.new("L", (8, 8))]).shape == (1, 512)


def test_missing_extras_raise_usage_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(UsageError) as exc:
        FastEmbedEncoder("m", "n")
    assert "datagate[semantic]" in (exc.value.hint or "")


def test_shift_detects_moved_cluster_and_auc():
    rng = np.random.default_rng(0)
    train = rng.standard_normal((600, 8)).astype(np.float32)
    same = rng.standard_normal((300, 8)).astype(np.float32)
    moved = same.copy()
    moved[:100] += 8.0  # a third of eval lives somewhere train never goes
    assert domain_auc(train, same, 0) < 0.65
    assert domain_auc(train, moved, 0) > 0.6
    shifted = rng.standard_normal((300, 8)).astype(np.float32) + 1.5
    assert domain_auc(train, shifted, 0) > 0.9
    none, found = cluster_shift(train, [same, moved], 0, ratio=5.0, min_support=20)
    assert none == []
    assert found and sum(f.eval_count for f in found) >= 90 and found[0].train_count <= 2
    low = project({"a": rng.standard_normal((300, 100)), "b": rng.standard_normal((50, 100))}, 0, k=16)
    assert low["a"].shape == (300, 16) and low["b"].shape == (50, 16)


def test_find_suspects_and_accuracy_gate():
    P = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.95, 0.05], [0.1, 0.9]])
    y = np.array([0, 1, 1, 1, 1])  # rows 2 and 3 disagree with their label
    s = find_suspects(P, y)
    assert [x.index for x in s] == [3, 2] and s[0].suggested == 0 and s[0].margin < s[1].margin
    assert balanced_accuracy(P, y) == pytest.approx((1.0 + 0.5) / 2)
    assert min_useful_accuracy(2) == 0.75 and min_useful_accuracy(10) == pytest.approx(0.55)


def test_tabular_feature_matrix():
    rows = [{"x": float(i), "c": "a", "const": 5, "ids": f"id{i}", "b": i % 2 == 0} for i in range(60)]
    rows[3]["x"] = None
    X, names = feature_matrix(rows)
    assert "x" in names and "c=a" not in names  # single-category column dropped
    assert not any(n.startswith("ids=") for n in names)  # 60 distinct strings > MAX_CATEGORIES (50)
    assert "const" not in names and "b" in names
    assert X.shape == (60, len(names)) and np.isfinite(X).all()
