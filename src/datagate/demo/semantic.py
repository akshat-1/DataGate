"""Deterministic fixtures for the semantic layer (Phase 4). `buggy=False` writes clean counterparts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from datagate.demo.leakage import _csv, _jsonl, _save, paragraph, vocabulary


def _reword(rng: np.random.RandomState, text: str, vocab: list[str]) -> str:
    """Paraphrase stand-in: reorder clauses, drop ~20% of words and swap ~10% for other words."""
    words = text.rstrip(".").lower().split()
    clauses = [words[i:i + 8] for i in range(0, len(words), 8)]
    rng.shuffle(clauses)
    out = []
    for clause in clauses:
        for w in clause:
            r = rng.random_sample()
            if r < 0.2:
                continue
            out.append(vocab[rng.randint(len(vocab))] if r < 0.3 else w)
    return " ".join(out).capitalize() + "."


def make_paraphrase_leak(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 240) -> Path:
    """Bug: 8 test texts are reworded copies of train texts (MinHash misses them, embeddings do not)."""
    rng = np.random.RandomState(seed)
    vocab = vocabulary(seed)
    train = [{"id": f"tr{i}", "text": paragraph(rng, vocab, int(rng.randint(50, 80))), "label": ["a", "b"][i % 2]}
             for i in range(rows)]
    test = [{"id": f"te{i}", "text": paragraph(rng, vocab, int(rng.randint(50, 80))), "label": ["a", "b"][i % 2]}
            for i in range(rows // 3)]
    if buggy:
        for j in range(8):
            src = train[j * 7]
            test.append({"id": f"te-para{j}", "text": _reword(rng, str(src["text"]), vocab), "label": src["label"]})
    _jsonl(root / "train.jsonl", train)
    _jsonl(root / "test.jsonl", test)
    return root


def palette_image(rng: np.random.RandomState, size: int = 128) -> Image.Image:
    """Smooth image built from a 3-colour palette that is distinct per image."""
    colors = rng.randint(0, 256, (3, 3)).astype(np.float32)
    weights = rng.random_sample((10, 10, 3)).astype(np.float32)
    weights /= weights.sum(axis=2, keepdims=True)
    small = np.clip(weights @ colors, 0, 255).astype(np.uint8)
    return Image.fromarray(small, "RGB").resize((size, size), Image.Resampling.BICUBIC)


def make_crop_leak(root: Path, seed: int = 0, *, buggy: bool = True, per_class: int = 30) -> Path:
    """Bug: val holds 55% centre crops of train images, scaled back up (pHash misses them)."""
    rng = np.random.RandomState(seed)
    kept: list[tuple[str, Image.Image]] = []
    for split, n in (("train", per_class), ("val", per_class // 3)):
        for cls in ("cat", "dog"):
            for i in range(n):
                img = palette_image(rng)
                _save(img, root / split / cls / f"img{i:03d}.png")
                if split == "train" and i < 3:
                    kept.append((cls, img))
    if buggy:
        for j, (cls, img) in enumerate(kept):
            w, h = img.size
            box = (int(w * 0.2), int(h * 0.25), int(w * 0.75), int(h * 0.8))
            crop = img.crop(box).resize((w, h), Image.Resampling.BILINEAR)
            _save(crop, root / "val" / cls / f"crop{j:03d}.jpg", "JPEG", quality=85)
    return root


def make_topic_shift(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 400,
                     novel_every: int = 3) -> Path:
    """Bug: every `novel_every`-th test text comes from a topic (vocabulary) that never appears in train
    (3 -> an unseen cluster; 1 -> the whole test split is shifted)."""
    rng = np.random.RandomState(seed)
    vocab = vocabulary(seed, 3000)
    common, novel = vocab[:2000], vocab[2000:]
    n_test = rows // 2
    train = [{"text": paragraph(rng, common, int(rng.randint(30, 50))), "label": ["x", "y"][i % 2]}
             for i in range(rows)]
    test = []
    for i in range(n_test):
        src = novel if buggy and i % novel_every == 0 else common
        test.append({"text": paragraph(rng, src, int(rng.randint(30, 50))), "label": ["x", "y"][i % 2]})
    _jsonl(root / "train.jsonl", train)
    _jsonl(root / "test.jsonl", test)
    return root


def make_blobs(root: Path, seed: int = 0, *, flip: float = 0.1, n: int = 1200, classes: int = 4,
               dims: int = 8, spread: float = 1.0) -> tuple[Path, set[str]]:
    """Gaussian blobs (tabular) with a fraction of labels flipped. Returns (root, flipped sample ids)."""
    rng = np.random.RandomState(seed)
    centers = rng.normal(0, 4.0, (classes, dims))
    y = rng.randint(0, classes, n)
    X = centers[y] + rng.normal(0, spread, (n, dims))
    flipped = rng.choice(n, int(n * flip), replace=False)
    given = y.copy()
    for i in flipped:
        given[i] = (y[i] + 1 + rng.randint(classes - 1)) % classes
    header = ["id", *[f"f{j}" for j in range(dims)], "label"]
    rows = [[f"r{i:05d}", *[round(float(v), 5) for v in X[i]], f"c{given[i]}"] for i in range(n)]
    _csv(root / "train.csv", header, rows)
    return root, {f"r{i:05d}" for i in flipped}
