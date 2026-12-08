"""Deterministic synthetic fixtures with seeded bugs (shared by `datagate demo`, tests and benchmarks)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

WORDS = ["model", "data", "training", "signal", "noise", "batch", "feature", "label", "sample", "tensor", "gradient", "loss", "accuracy", "split", "validation", "pipeline", "vision", "language", "image", "text", "audio", "robust", "shift", "drift", "leak", "clean", "audit"]


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    def cell(v: object) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            if np.isnan(v):
                return "nan"
            if np.isinf(v):
                return "inf" if v > 0 else "-inf"
            return f"{v:.6g}"
        return str(v)

    lines = [",".join(header)] + [",".join(cell(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_tabular(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 300) -> Path:
    """train/val/test CSVs. Bugs: NaN & Inf features, constant column, missing labels, val schema drift."""
    rng = np.random.RandomState(seed)
    root.mkdir(parents=True, exist_ok=True)
    cities = ["paris", "tokyo", "lima", "oslo"]
    header = ["id", "f1", "f2", "f3", "city", "const_col", "label"]

    def gen(n: int, start: int) -> list[list[object]]:
        out: list[list[object]] = []
        for i in range(n):
            out.append([start + i, float(rng.normal()), float(rng.normal(5, 2)), int(rng.randint(0, 100)),
                        cities[rng.randint(0, 4)], "v1" if buggy else f"v{rng.randint(0, 3)}",
                        "ABC"[rng.randint(0, 3)]])
        return out

    train = gen(rows, 0)
    val = gen(rows // 4, 10_000)
    test = gen(rows // 4, 20_000)
    if buggy:
        for i in (3, 17, 42, 99, 150):
            train[i][1] = float("nan")
        for i in (7, 88):
            train[i][2] = float("inf")
        for i in (5, 6, 60, 61, 62, 200):
            train[i][6] = None
        val_header = [*header, "leak_col"]
        val = [[*r[:3], f"x{r[3]}", *r[4:], round(float(rng.random()), 3)] for r in val]
        _write_csv(root / "val.csv", val_header, val)
    else:
        _write_csv(root / "val.csv", header, val)
    _write_csv(root / "train.csv", header, train)
    _write_csv(root / "test.csv", header, test)
    return root


def _png(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_images(root: Path, seed: int = 0, *, buggy: bool = True, per_class: int = 20) -> Path:
    """images/{train,val}/{cat,dog}. Bugs: truncated JPEG, empty PNG, RGBA & L modes, 10:1 banner."""
    rng = np.random.RandomState(seed)
    for split, n in (("train", per_class), ("val", max(4, per_class // 3))):
        for cls, base in (("cat", 60), ("dog", 180)):
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                arr = np.clip(rng.normal(base, 40, (32, 32, 3)), 0, 255).astype(np.uint8)
                ext, fmt = (".jpg", "JPEG") if i % 2 else (".png", "PNG")
                (d / f"{cls}_{i:03d}{ext}").write_bytes(_png(Image.fromarray(arr, "RGB"), fmt))
    if buggy:
        good = _png(Image.fromarray(np.full((64, 64, 3), 128, np.uint8), "RGB"), "JPEG")
        (root / "train/cat/corrupt_001.jpg").write_bytes(good[: len(good) // 2])
        (root / "train/dog/empty_001.png").write_bytes(b"")
        rgba = Image.fromarray(np.full((32, 32, 4), 200, np.uint8), "RGBA")
        (root / "train/cat/rgba_001.png").write_bytes(_png(rgba))
        gray = Image.fromarray(np.full((32, 32), 90, np.uint8), "L")
        (root / "train/dog/gray_001.png").write_bytes(_png(gray))
        banner = Image.fromarray(np.full((20, 200, 3), 30, np.uint8), "RGB")
        (root / "val/cat/banner_001.png").write_bytes(_png(banner))
    return root


def _sentence(rng: np.random.RandomState, n_words: int) -> str:
    return " ".join(WORDS[rng.randint(0, len(WORDS))] for _ in range(n_words)).capitalize() + "."


def make_text(root: Path, seed: int = 0, *, buggy: bool = True, rows: int = 120) -> Path:
    """text/{train,test}.jsonl. Bugs: latin-1 encoded line, whitespace-only text, missing labels."""
    rng = np.random.RandomState(seed)
    root.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", rows), ("test", rows // 3)):
        lines: list[bytes] = []
        for i in range(n):
            rec: dict[str, Any] = {"id": f"{split}-{i}", "text": _sentence(rng, int(rng.randint(10, 25))),
                   "label": ["positive", "negative"][rng.randint(0, 2)]}
            if buggy and split == "train":
                if i in (4, 40):
                    rec["text"] = "   "
                if i in (9, 10, 11):
                    rec["label"] = None
            line = json.dumps(rec, ensure_ascii=False)
            if buggy and split == "train" and i == 20:
                rec["text"] = "Le café était très bon, merci beaucoup à toute l'équipe."
                lines.append(json.dumps(rec, ensure_ascii=False).encode("latin-1"))
                continue
            lines.append(line.encode("utf-8"))
        (root / f"{split}.jsonl").write_bytes(b"\n".join(lines) + b"\n")
    return root


def make_all(root: Path, seed: int = 0, *, buggy: bool = True) -> dict[str, Path]:
    from datagate.demo.leakage import make_all_leakage

    return {
        "tabular": make_tabular(root / "tabular", seed, buggy=buggy),
        "images": make_images(root / "images", seed, buggy=buggy),
        "text": make_text(root / "text", seed, buggy=buggy),
        **make_all_leakage(root, seed, buggy=buggy),
    }
