"""Deterministic in-memory fixture builders for remote / streaming tests."""

from __future__ import annotations

import io
import tarfile
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def tabular_table(n: int, seed: int = 0, *, split: str | None = None) -> pa.Table:
    rng = np.random.RandomState(seed)
    cols = {
        "id": pa.array([f"r{seed}-{i}" for i in range(n)]),
        "x1": pa.array(rng.normal(size=n)),
        "x2": pa.array(rng.normal(5, 2, size=n)),
        "x3": pa.array(rng.randint(0, 1000, size=n)),
        "cat": pa.array(np.array(["a", "b", "c", "d"])[rng.randint(0, 4, size=n)]),
        "label": pa.array(np.array(["neg", "pos"])[rng.randint(0, 2, size=n)]),
    }
    if split is not None:
        cols["split"] = pa.array([split] * n)
    return pa.table(cols)


def parquet_bytes(table: pa.Table, row_group_size: int = 1000) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=row_group_size, compression="zstd")
    return buf.getvalue()


def csv_bytes(table: pa.Table) -> bytes:
    import pyarrow.csv as pacsv

    buf = io.BytesIO()
    pacsv.write_csv(table, buf)
    return buf.getvalue()


def jsonl_bytes(table: pa.Table) -> bytes:
    import json

    return b"".join(json.dumps(r).encode() + b"\n" for r in table.to_pylist())


def png_bytes(color: tuple[int, int, int] = (120, 30, 200), size: tuple[int, int] = (16, 16), mode: str = "RGB") -> bytes:
    from PIL import Image

    img = Image.new(mode, size, color if mode == "RGB" else color[0])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def image_zip(classes: int = 3, per_class: int = 5, splits: tuple[str, ...] = ("train", "val")) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for split in splits:
            for c in range(classes):
                for i in range(per_class):
                    zf.writestr(f"ds/{split}/class{c}/img_{i:03d}.png", png_bytes((c * 60, i * 10, 90)))
    return buf.getvalue()


def image_targz(classes: int = 2, per_class: int = 4) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for split in ("train", "test"):
            for c in range(classes):
                for i in range(per_class):
                    data = png_bytes((c * 90, i * 20, 40))
                    info = tarfile.TarInfo(f"{split}/class{c}/img_{i}.png")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def zip_bomb_bytes(size_mb: int = 20) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train/bomb.csv", b"a,b\n" + b"0,0\n" * (size_mb * 1024 * 256))
        zf.writestr("train/ok.csv", b"a,label\n1,x\n2,y\n")
    return buf.getvalue()
