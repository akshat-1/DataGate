"""Deterministic leakage / distribution fixtures (shared by `demo`, tests and later the benchmark harness).

Each generator writes a small dataset under `root`; `buggy=False` writes a clean, stratified counterpart
that must produce no HIGH/CRITICAL leakage or distribution findings.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image

_SYLLABLES = ["ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pe", "da", "zo", "ri", "fa", "gu", "be", "xo",
              "le", "tu", "si", "ma", "po", "ne", "hi", "wa", "ju", "ce", "bo", "ly", "qu", "en"]


def vocabulary(seed: int = 0, size: int = 3000) -> list[str]:
    rng = np.random.RandomState(seed + 99)
    words: set[str] = set()
    while len(words) < size:
        words.add("".join(_SYLLABLES[i] for i in rng.randint(0, len(_SYLLABLES), rng.randint(2, 4))))
    return sorted(words)


def paragraph(rng: np.random.RandomState, vocab: list[str], n_words: int) -> str:
    return " ".join(vocab[i] for i in rng.randint(0, len(vocab), n_words)).capitalize() + "."


def smooth_image(rng: np.random.RandomState, size: int = 96, grid: int = 12, mode: str = "RGB") -> Image.Image:
    small = rng.randint(0, 255, (grid, grid, 3)).astype(np.uint8)
    img = Image.fromarray(small, "RGB").resize((size, size), Image.Resampling.BICUBIC)
    return img.convert(mode) if mode != "RGB" else img


def _save(img: Image.Image, path: Path, fmt: str = "PNG", **kw: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    path.write_bytes(buf.getvalue())


def _jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ---- (a) image near-duplicates + (e) grayscale shortcut ----------------------------------------
def make_image_leak(root: Path, seed: int = 0, *, buggy: bool = True, per_class: int = 24,
                    shortcut: bool = False) -> Path:
    """Bug: val contains train images resized to 0.8x and re-saved as JPEG q=70.
    With shortcut=True, every image of class `zebra` is grayscale (L) while other classes are RGB."""
    rng = np.random.RandomState(seed)
    classes = ("apple", "zebra", "maple")
    kept: list[tuple[str, Image.Image]] = []
    for split, n in (("train", per_class), ("val", max(8, per_class // 3))):
        for cls in classes:
            for i in range(n):
                mode = "L" if shortcut and buggy and cls == "zebra" else "RGB"
                img = smooth_image(rng, mode=mode)
                _save(img, root / split / cls / f"img{i:03d}.png")
                if split == "train" and i < 2:
                    kept.append((cls, img))
    if buggy and not shortcut:
        for j, (cls, img) in enumerate(kept[:4]):
            small = img.resize((int(img.width * 0.8), int(img.height * 0.8)), Image.Resampling.BILINEAR)
            _save(small.convert("RGB"), root / "val" / cls / f"copy{j:03d}.jpg", "JPEG", quality=70)
    return root


# ---- (b) text near-duplicates, exact duplicates, conflicting labels ---------------------------
def make_text_leak(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 200) -> Path:
    """Bugs: a test text equal to a train text with 3 words edited; an exact train text copied into test;
    the same text labelled twice with different labels. Short answers ("yes") repeat benignly."""
    rng = np.random.RandomState(seed)
    vocab = vocabulary(seed)
    train = [{"id": f"tr{i}", "text": paragraph(rng, vocab, int(rng.randint(60, 90))), "label": ["pos", "neg"][i % 2]}
             for i in range(rows)]
    test = [{"id": f"te{i}", "text": paragraph(rng, vocab, int(rng.randint(60, 90))), "label": ["pos", "neg"][i % 2]}
            for i in range(rows // 4)]
    for i in range(6):  # benign: short template answers
        train.append({"id": f"tr-short{i}", "text": "yes", "label": "pos"})
    if buggy:
        words = str(train[0]["text"]).split()
        for k in (5, 20, 40):
            words[k] = "edited"
        test.append({"id": "te-near", "text": " ".join(words), "label": train[0]["label"]})
        test.append({"id": "te-exact", "text": train[1]["text"], "label": train[1]["label"]})
        train.append({"id": "tr-conflict", "text": train[2]["text"], "label": "neg" if train[2]["label"] == "pos" else "pos"})
    _jsonl(root / "train.jsonl", train)
    _jsonl(root / "test.jsonl", test)
    return root


# ---- (c) temporal overlap ---------------------------------------------------------------------
def make_temporal(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 400) -> Path:
    """Sensor readings per device. Clean: val is strictly after train. Bug: 10% of val rows predate train end."""
    rng = np.random.RandomState(seed)
    t0 = datetime(2023, 1, 1, tzinfo=timezone.utc)
    header = ["device_id", "timestamp", "reading", "load", "label"]

    def rows_for(n: int, start: datetime, span_days: int) -> list[list[object]]:
        out: list[list[object]] = []
        for _ in range(n):
            ts = start + timedelta(minutes=int(rng.randint(0, span_days * 24 * 60)))
            reading = float(rng.normal())
            out.append([f"dev{rng.randint(0, 20):02d}", ts.strftime("%Y-%m-%dT%H:%M:%S"), round(reading, 4),
                        round(float(rng.random()), 4), int(reading > 0)])
        return out

    train = rows_for(rows, t0, 180)
    val = rows_for(rows // 4, t0 + timedelta(days=181), 30)
    if buggy:
        val[: len(val) // 10] = rows_for(len(val) // 10, t0 + timedelta(days=30), 60)
    _csv(root / "train.csv", header, train)
    _csv(root / "val.csv", header, val)
    return root


# ---- (d) group overlap ------------------------------------------------------------------------
def make_group(root: Path, seed: int = 0, *, buggy: bool = True, users: int = 60, per_user: int = 5) -> Path:
    """Rows per user. Clean: users are disjoint between train and test. Bug: 20% of test users are in train."""
    rng = np.random.RandomState(seed)
    header = ["user_id", "age", "sessions", "spend", "label"]
    ids = [f"u{i:04d}" for i in range(users)]
    n_test = users // 4
    train_users, test_users = ids[n_test:], ids[:n_test]
    if buggy:
        test_users = test_users[: n_test - n_test // 5] + train_users[: n_test // 5]

    def rows_for(us: list[str]) -> list[list[object]]:
        out: list[list[object]] = []
        for u in us:
            age = int(rng.randint(18, 80))
            for _ in range(per_user):
                spend = round(float(rng.gamma(2.0, 20.0)), 2)
                out.append([u, age, int(rng.randint(1, 50)), spend, int(spend > 40)])
        return out

    _csv(root / "train.csv", header, rows_for(train_users))
    _csv(root / "test.csv", header, rows_for(test_users))
    return root


def make_all_leakage(root: Path, seed: int = 0, *, buggy: bool = True) -> dict[str, Path]:
    return {
        "image_near": make_image_leak(root / "image_near", seed, buggy=buggy),
        "text_near": make_text_leak(root / "text_near", seed, buggy=buggy),
        "temporal": make_temporal(root / "temporal", seed, buggy=buggy),
        "group": make_group(root / "group", seed, buggy=buggy),
        "shortcut": make_image_leak(root / "shortcut", seed, buggy=buggy, shortcut=True),
    }
