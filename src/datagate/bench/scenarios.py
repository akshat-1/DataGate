"""Benchmark scenarios: one seeded bug per scenario, or a clean control, generated offline and deterministically.

Each scenario writes its data under a work directory and says how to run it: a dataset audit (a local path, or a URL
on the embedded mock server), a static code check, or a live loader probe. `expected` holds the rule codes the run
must report, or `error:<Class>` for a typed access error. A benign scenario must report no HIGH/CRITICAL finding
and none of its `forbidden` rules. `allowed` lists HIGH/CRITICAL rules that the seeded bug legitimately implies too.
"""

from __future__ import annotations

import csv
import io
import json
import os
import tarfile
import textwrap
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from datagate.demo.leakage import (
    make_group,
    make_image_leak,
    make_temporal,
    make_text_leak,
    paragraph,
    smooth_image,
    vocabulary,
)

if TYPE_CHECKING:
    from datagate.testing.mock_http import MockServer

CATEGORIES = ("integrity", "leakage", "distribution", "remote", "code", "probe", "benign")
CODE_RULES = frozenset({"FIT_BEFORE_SPLIT", "TRAIN_EVAL_NORM_DRIFT", "RANDOM_AUG_IN_EVAL",
                        "EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED", "UNSEEDED_DATALOADER_WORKERS", "DROP_LAST_EVAL_DATA",
                        "TARGET_LEAK_FEATURE_COL"})


@dataclass
class Run:
    """How the worker executes a built scenario."""

    kind: str  # audit | code | probe
    target: str
    config: dict[str, Any] = field(default_factory=dict)
    pythonpath: list[str] = field(default_factory=list)


class BuildContext:
    """Given to a scenario builder: its data directory, the seed, env vars to set, and mock servers to start."""

    def __init__(self, root: Path, seed: int) -> None:
        self.root = root
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.env: dict[str, str] = {}
        self._servers: list[MockServer] = []

    def server(self) -> MockServer:
        from datagate.testing.mock_http import MockServer

        srv = MockServer().start()
        self._servers.append(srv)
        return srv

    def close(self) -> None:
        for srv in self._servers:
            srv.stop()


@dataclass(frozen=True)
class Scenario:
    name: str
    category: str
    modality: str
    build: Callable[[BuildContext], Run]
    expected: frozenset[str] = frozenset()
    benign: bool = False
    remote: bool = False
    allowed: frozenset[str] = frozenset()
    forbidden: frozenset[str] = frozenset()
    description: str = ""


SCENARIOS: list[Scenario] = []


def scenario(name: str, category: str, modality: str, expected: Iterable[str] = (), *, remote: bool = False,
             allowed: Iterable[str] = (), forbidden: Iterable[str] = ()) -> Callable[[Callable[[BuildContext], Run]],
                                                                                    Callable[[BuildContext], Run]]:
    def register(fn: Callable[[BuildContext], Run]) -> Callable[[BuildContext], Run]:
        SCENARIOS.append(Scenario(name, category, modality, fn, frozenset(expected), category == "benign", remote,
                                  frozenset(allowed), frozenset(forbidden), " ".join((fn.__doc__ or "").split())))
        return fn
    return register


def get_scenario(name: str) -> Scenario:
    for sc in SCENARIOS:
        if sc.name == name:
            return sc
    raise KeyError(name)


# ---- generators --------------------------------------------------------------------------------
CLASSES = ("apple", "zebra", "maple")
TAB_HEADER = ["id", "f1", "f2", "f3", "label"]
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_csv_bytes(header, rows))


def _csv_bytes(header: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _parquet_bytes(header: list[str], rows: list[list[Any]]) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({h: [r[i] for r in rows] for i, h in enumerate(header)})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return bytes(sink.getvalue().to_pybytes())


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _image_folder(root: Path, rng: np.random.RandomState, *, classes: tuple[str, ...] = CLASSES,
                  per_split: tuple[tuple[str, int], ...] = (("train", 24), ("val", 8)), size: int = 64,
                  name: Callable[[str, int], str] = lambda cls, i: f"img{i:03d}") -> dict[tuple[str, str], list[Path]]:
    """split/class folders of distinct smooth PNGs."""
    out: dict[tuple[str, str], list[Path]] = {}
    for split, n in per_split:
        for cls in classes:
            for i in range(n):
                path = root / split / cls / f"{name(cls, i)}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                smooth_image(rng, size=size).save(path)
                out.setdefault((split, cls), []).append(path)
    return out


def _image_archive(rng: np.random.RandomState, kind: str, per_split: tuple[tuple[str, int], ...],
                   classes: tuple[str, ...] = CLASSES) -> bytes:
    """Class-sorted members (split/class/imgNNN.png) in a ZIP or a tar.gz."""
    members = [(f"{split}/{cls}/img{i:03d}.png", _png_bytes(smooth_image(rng, size=32)))
               for split, n in per_split for cls in classes for i in range(n)]
    buf = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for name, data in members:
                zf.writestr(zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0)), data)
    else:
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _tab_rows(rng: np.random.RandomState, n: int, *, start: int = 0,
              labels: tuple[str, ...] = ("a", "b", "c")) -> list[list[Any]]:
    return [[f"r{start + i}", round(float(rng.normal()), 6), round(float(rng.normal(5, 2)), 6),
             int(rng.randint(0, 100)), labels[i % len(labels)]] for i in range(n)]


def _tabular(root: Path, rng: np.random.RandomState, train: list[list[Any]] | None = None,
             test: list[list[Any]] | None = None) -> None:
    _write_csv(root / "train.csv", TAB_HEADER, train if train is not None else _tab_rows(rng, 400))
    _write_csv(root / "test.csv", TAB_HEADER, test if test is not None else _tab_rows(rng, 100, start=10_000))


def _texts(rng: np.random.RandomState, vocab: list[str], n: int, prefix: str) -> list[dict[str, Any]]:
    return [{"id": f"{prefix}{i}", "text": paragraph(rng, vocab, int(rng.randint(60, 90))),
             "label": ("pos", "neg")[i % 2]} for i in range(n)]


def _windows(rng: np.random.RandomState, start_day: int, n: int, *, step: int = 3,
             length: int = 14) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for i in range(n):
        start = T0 + timedelta(days=start_day + i * step)
        rows.append([start.date().isoformat(), (start + timedelta(days=length)).date().isoformat(),
                     round(float(rng.normal()), 4), int(rng.random_sample() > 0.5)])
    return rows


WINDOW_HEADER = ["window_start", "window_end", "value", "label"]
WINDOW_CONFIG = {"dataset": {"window_start_column": "window_start", "window_end_column": "window_end"}}


# ---- integrity ---------------------------------------------------------------------------------
@scenario("corrupt_jpeg", "integrity", "image", {"CORRUPT_IMAGE"})
def _corrupt_jpeg(ctx: BuildContext) -> Run:
    """A JPEG truncated to 60% of its bytes among clean PNG class folders."""
    _image_folder(ctx.root, ctx.rng)
    buf = io.BytesIO()
    smooth_image(ctx.rng, size=64).save(buf, "JPEG", quality=90)
    data = buf.getvalue()
    (ctx.root / "train" / "apple" / "broken.jpg").write_bytes(data[: len(data) * 6 // 10])
    return Run("audit", str(ctx.root))


@scenario("zero_byte_file", "integrity", "image", {"ZERO_BYTE_FILE"}, allowed={"CORRUPT_IMAGE"})
def _zero_byte(ctx: BuildContext) -> Run:
    """An empty PNG among clean class folders."""
    _image_folder(ctx.root, ctx.rng)
    (ctx.root / "train" / "zebra" / "empty.png").write_bytes(b"")
    return Run("audit", str(ctx.root))


@scenario("nan_inf_feature", "integrity", "tabular", {"NAN_INF_VALUES"})
def _nan_feature(ctx: BuildContext) -> Run:
    """A numeric feature holding NaN, +Inf and -Inf values."""
    train = _tab_rows(ctx.rng, 400)
    for i in (3, 50, 120):
        train[i][2] = float("inf")
    train[200][2] = float("-inf")
    for i in (7, 99):
        train[i][1] = float("nan")
    _tabular(ctx.root, ctx.rng, train)
    return Run("audit", str(ctx.root))


@scenario("inf_regression_label", "integrity", "tabular", {"NAN_INF_VALUES"})
def _inf_label(ctx: BuildContext) -> Run:
    """A continuous regression target with infinite values."""
    def rows(n: int, start: int) -> list[list[Any]]:
        out: list[list[Any]] = []
        for i in range(n):
            x1, x2 = float(ctx.rng.normal()), float(ctx.rng.normal())
            out.append([f"r{start + i}", round(x1, 6), round(x2, 6), round(3 * x1 - x2 + float(ctx.rng.normal(0, .1)), 6)])
        return out
    train = rows(400, 0)
    for i in (11, 222, 333):
        train[i][3] = float("inf")
    _write_csv(ctx.root / "train.csv", ["id", "x1", "x2", "target"], train)
    _write_csv(ctx.root / "test.csv", ["id", "x1", "x2", "target"], rows(100, 10_000))
    return Run("audit", str(ctx.root))


@scenario("mixed_image_modes", "integrity", "image", {"MIXED_IMAGE_MODES"})
def _mixed_modes(ctx: BuildContext) -> Run:
    """A few grayscale and RGBA images scattered over classes of an RGB dataset."""
    files = _image_folder(ctx.root, ctx.rng)
    for (split, cls), idx, mode in ((("train", "apple"), 3, "L"), (("train", "zebra"), 5, "RGBA"),
                                    (("val", "maple"), 1, "L"), (("train", "maple"), 9, "RGBA")):
        path = files[(split, cls)][idx]
        Image.open(path).convert(mode).save(path)
    return Run("audit", str(ctx.root))


@scenario("bad_text_encoding", "integrity", "text", {"BAD_TEXT_ENCODING"})
def _bad_encoding(ctx: BuildContext) -> Run:
    """One JSONL line written in Latin-1 inside a UTF-8 file."""
    vocab = vocabulary(ctx.seed)
    train = _texts(ctx.rng, vocab, 120, "tr")
    _write_jsonl(ctx.root / "test.jsonl", _texts(ctx.rng, vocab, 30, "te"))
    lines = [json.dumps(r, ensure_ascii=False).encode("utf-8") for r in train]
    lines.insert(10, json.dumps({"id": "tr-latin1", "text": "café crème brûlée, naïve résumé of the façade",
                                 "label": "pos"}, ensure_ascii=False).encode("latin-1"))
    (ctx.root / "train.jsonl").write_bytes(b"\n".join(lines) + b"\n")
    return Run("audit", str(ctx.root))


@scenario("schema_drift", "integrity", "tabular", {"SCHEMA_MISMATCH"})
def _schema_drift(ctx: BuildContext) -> Run:
    """The validation CSV lacks a feature column that training has."""
    cities = ("paris", "lima", "oslo", "pune")
    header = ["id", "age", "income", "city", "label"]

    def rows(n: int, start: int) -> list[list[Any]]:
        return [[start + i, int(ctx.rng.randint(18, 90)), round(float(ctx.rng.lognormal(10, 0.5)), 2),
                 cities[int(ctx.rng.randint(0, 4))], ("yes", "no")[i % 2]] for i in range(n)]
    _write_csv(ctx.root / "train.csv", header, rows(300, 0))
    _write_csv(ctx.root / "val.csv", ["id", "age", "city", "label"],
               [[r[0], r[1], r[3], r[4]] for r in rows(80, 10_000)])
    return Run("audit", str(ctx.root))


@scenario("zip_bomb_member", "integrity", "archive", {"OVERSIZED_MEMBER"})
def _zip_bomb(ctx: BuildContext) -> Run:
    """A ZIP whose extra member inflates ~1000x (16 MiB of repeated rows)."""
    path = ctx.root / "data.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train.csv", _csv_bytes(TAB_HEADER, _tab_rows(ctx.rng, 300)))
        zf.writestr("test.csv", _csv_bytes(TAB_HEADER, _tab_rows(ctx.rng, 80, start=10_000)))
        zf.writestr("train_extra.csv", b"a,b\n" + b"0,0\n" * (4 * 1024 * 1024))
    return Run("audit", str(path))


# ---- leakage -----------------------------------------------------------------------------------
@scenario("exact_image_dup", "leakage", "image", {"EXACT_DUP_CROSS_SPLIT"}, allowed={"NEAR_DUP_IMAGE_CROSS_SPLIT"})
def _exact_image(ctx: BuildContext) -> Run:
    """Three training images copied byte-for-byte into validation under new names."""
    files = _image_folder(ctx.root, ctx.rng)
    for j, cls in enumerate(CLASSES):
        (ctx.root / "val" / cls / f"copy{j:03d}.png").write_bytes(files[("train", cls)][j].read_bytes())
    return Run("audit", str(ctx.root))


@scenario("resized_image_dup", "leakage", "image", {"NEAR_DUP_IMAGE_CROSS_SPLIT"})
def _resized_image(ctx: BuildContext) -> Run:
    """Training images resized to 0.8x and re-saved as JPEG q=70 in validation."""
    make_image_leak(ctx.root, ctx.seed, buggy=True)
    return Run("audit", str(ctx.root))


@scenario("text_near_dup", "leakage", "text", {"NEAR_DUP_TEXT_CROSS_SPLIT"})
def _text_near(ctx: BuildContext) -> Run:
    """A test document equal to a training document with three words edited."""
    vocab = vocabulary(ctx.seed)
    train = _texts(ctx.rng, vocab, 200, "tr")
    test = _texts(ctx.rng, vocab, 50, "te")
    words = str(train[0]["text"]).split()
    for k in (5, 20, 40):
        words[k] = "edited"
    test.append({"id": "te-near", "text": " ".join(words), "label": train[0]["label"]})
    _write_jsonl(ctx.root / "train.jsonl", train)
    _write_jsonl(ctx.root / "test.jsonl", test)
    return Run("audit", str(ctx.root))


@scenario("tabular_row_dup", "leakage", "tabular", {"TABULAR_ROW_DUP_CROSS_SPLIT"})
def _tabular_row(ctx: BuildContext) -> Run:
    """Ten training rows copied into the test split with fresh ids."""
    train = _tab_rows(ctx.rng, 400)
    test = _tab_rows(ctx.rng, 100, start=10_000)
    test += [[f"copy{i}", *train[i * 7][1:]] for i in range(10)]
    _tabular(ctx.root, ctx.rng, train, test)
    return Run("audit", str(ctx.root))


@scenario("conflicting_label_dup", "leakage", "text", {"CONFLICTING_LABEL_DUP"})
def _conflict(ctx: BuildContext) -> Run:
    """The same training document appears twice with opposite labels."""
    vocab = vocabulary(ctx.seed)
    train = _texts(ctx.rng, vocab, 200, "tr")
    train.append({"id": "tr-conflict", "text": train[2]["text"],
                  "label": "neg" if train[2]["label"] == "pos" else "pos"})
    _write_jsonl(ctx.root / "train.jsonl", train)
    _write_jsonl(ctx.root / "test.jsonl", _texts(ctx.rng, vocab, 50, "te"))
    return Run("audit", str(ctx.root))


@scenario("temporal_overlap", "leakage", "timeseries", {"TEMPORAL_OVERLAP"})
def _temporal(ctx: BuildContext) -> Run:
    """10% of validation readings predate the end of the training period."""
    make_temporal(ctx.root, ctx.seed, buggy=True)
    return Run("audit", str(ctx.root))


@scenario("sliding_window_overlap", "leakage", "timeseries", {"TEMPORAL_WINDOW_OVERLAP"},
          allowed={"TEMPORAL_OVERLAP"})
def _sliding(ctx: BuildContext) -> Run:
    """14-day sliding windows: the first test windows overlap the last training windows."""
    _write_csv(ctx.root / "train.csv", WINDOW_HEADER, _windows(ctx.rng, 0, 100))
    _write_csv(ctx.root / "test.csv", WINDOW_HEADER, _windows(ctx.rng, 300, 30))
    return Run("audit", str(ctx.root), WINDOW_CONFIG)


@scenario("group_overlap", "leakage", "tabular", {"GROUP_OVERLAP"})
def _group(ctx: BuildContext) -> Run:
    """20% of test users also have rows in training."""
    make_group(ctx.root, ctx.seed, buggy=True)
    return Run("audit", str(ctx.root))


@scenario("path_prefix_group", "leakage", "image", {"GROUP_OVERLAP"})
def _path_group(ctx: BuildContext) -> Run:
    """Images named <patient>_<n>.png; two patients have images in both splits."""
    for p in range(1, 13):
        for k in range(6):
            split = "train" if p <= 8 or (p <= 10 and k < 3) else "val"
            path = ctx.root / split / ("benign", "malignant")[k % 2] / f"p{p:02d}_{k:02d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            smooth_image(ctx.rng, size=64).save(path)
    return Run("audit", str(ctx.root))


# ---- distribution ------------------------------------------------------------------------------
@scenario("class_imbalance", "distribution", "tabular", {"CLASS_IMBALANCE"})
def _imbalance(ctx: BuildContext) -> Run:
    """A 30:1 majority class in both splits."""
    labels = ("neg",) * 30 + ("pos",)
    _tabular(ctx.root, ctx.rng, _tab_rows(ctx.rng, 620, labels=labels),
             _tab_rows(ctx.rng, 155, start=10_000, labels=labels))
    return Run("audit", str(ctx.root))


@scenario("unseen_eval_label", "distribution", "tabular", {"UNSEEN_EVAL_LABEL"}, allowed={"LABEL_SHIFT"})
def _unseen(ctx: BuildContext) -> Run:
    """The test split contains a class that never occurs in training."""
    test = _tab_rows(ctx.rng, 90, start=10_000) + _tab_rows(ctx.rng, 15, start=20_000, labels=("d",))
    _tabular(ctx.root, ctx.rng, _tab_rows(ctx.rng, 300), test)
    return Run("audit", str(ctx.root))


@scenario("label_shift", "distribution", "tabular", {"LABEL_SHIFT"})
def _shift(ctx: BuildContext) -> Run:
    """Training is 50/50; the test split is 90/10."""
    _tabular(ctx.root, ctx.rng, _tab_rows(ctx.rng, 400, labels=("pos", "neg")),
             _tab_rows(ctx.rng, 100, start=10_000, labels=("pos",) * 9 + ("neg",)))
    return Run("audit", str(ctx.root))


@scenario("grayscale_shortcut", "distribution", "image", {"SPURIOUS_SHORTCUT"})
def _grayscale(ctx: BuildContext) -> Run:
    """Every image of one class is grayscale; the other classes are RGB."""
    make_image_leak(ctx.root, ctx.seed, buggy=True, shortcut=True)
    return Run("audit", str(ctx.root))


@scenario("filename_token_shortcut", "distribution", "image", {"SPURIOUS_SHORTCUT"})
def _filename_shortcut(ctx: BuildContext) -> Run:
    """Files of one class are named scan_NNN, the others img_NNN."""
    _image_folder(ctx.root, ctx.rng, classes=("normal", "tumor"), per_split=(("train", 30), ("val", 10)),
                  name=lambda cls, i: f"{'scan' if cls == 'tumor' else 'img'}_{i:03d}")
    return Run("audit", str(ctx.root))


# ---- remote (embedded mock server) -------------------------------------------------------------
@scenario("remote_sorted_targz_skew", "remote", "archive", {"REMOTE_SAMPLING_SKEW"}, remote=True)
def _remote_skew(ctx: BuildContext) -> Run:
    """A class-sorted .tar.gz read as a stream with a 30-sample budget."""
    url = ctx.server().add("/data/images.tar.gz", _image_archive(ctx.rng, "tar.gz", (("train", 40),)))
    return Run("audit", url, {"remote": {"max_samples": 30}})


@scenario("remote_hf_gated", "remote", "tabular", {"error:GatedRepo"}, remote=True)
def _remote_gated(ctx: BuildContext) -> Run:
    """A gated Hugging Face dataset requested without a token."""
    from datagate.testing.fake_hosts import mount_hf_dataset

    srv = ctx.server()
    mount_hf_dataset(srv, "bench/gated", {"train.csv": _csv_bytes(TAB_HEADER, _tab_rows(ctx.rng, 50))}, gated=True)
    ctx.env["HF_ENDPOINT"] = srv.base
    return Run("audit", "hf://datasets/bench/gated")


@scenario("remote_kaggle_rules", "remote", "tabular", {"error:RulesNotAccepted"}, remote=True)
def _remote_kaggle(ctx: BuildContext) -> Run:
    """A Kaggle competition whose rules were not accepted (HTTP 403 on the file list)."""
    from datagate.testing.fake_hosts import mount_kaggle

    srv = ctx.server()
    mount_kaggle(srv, srv, files={"train.csv": _csv_bytes(TAB_HEADER, _tab_rows(ctx.rng, 50))},
                 competition="bench-comp", rules_accepted=False)
    cfg_dir = ctx.root / "kaggle"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cred = cfg_dir / "kaggle.json"
    cred.write_text(json.dumps({"username": "bench", "key": "bench-not-a-real-key"}))
    os.chmod(cred, 0o600)
    ctx.env.update({"DATAGATE_KAGGLE_API": srv.url("/api/v1"), "KAGGLE_CONFIG_DIR": str(cfg_dir)})
    return Run("audit", "https://www.kaggle.com/competitions/bench-comp")


@scenario("remote_drive_quota", "remote", "tabular", {"error:RateLimited"}, remote=True)
def _remote_drive(ctx: BuildContext) -> Run:
    """A Google Drive file answering with the 'too many users' quota page."""
    from datagate.testing.fake_hosts import mount_gdrive_file

    srv = ctx.server()
    fid = "1BenchQuotaFileId0"
    mount_gdrive_file(srv, fid, "train.csv", _csv_bytes(TAB_HEADER, _tab_rows(ctx.rng, 50)), mode="quota")
    for var in ("DATAGATE_GDRIVE_USERCONTENT", "DATAGATE_GDRIVE_WEB", "DATAGATE_GDRIVE_DOCS"):
        ctx.env[var] = srv.base
    ctx.env["DATAGATE_GDRIVE_API"] = srv.url("/drive/v3")
    return Run("audit", f"https://drive.google.com/file/d/{fid}/view")


@scenario("remote_rangeless_zip", "remote", "archive", {"REMOTE_RANGE_UNSUPPORTED"}, remote=True)
def _remote_rangeless(ctx: BuildContext) -> Run:
    """An image ZIP on a host that ignores HTTP Range requests (staged within the budget)."""
    data = _image_archive(ctx.rng, "zip", (("train", 10), ("val", 4)))
    return Run("audit", ctx.server().add("/data/images.zip", data, range_ok=False))


@scenario("remote_hf_row_leak", "remote", "tabular", {"TABULAR_ROW_DUP_CROSS_SPLIT"}, remote=True)
def _remote_hf_leak(ctx: BuildContext) -> Run:
    """Parquet train/test shards on a Hugging Face host; 12 training rows reappear in test."""
    from datagate.testing.fake_hosts import mount_hf_dataset

    train = _tab_rows(ctx.rng, 2000)
    test = _tab_rows(ctx.rng, 400, start=10_000) + [[f"copy{i}", *train[i * 11][1:]] for i in range(12)]
    srv = ctx.server()
    mount_hf_dataset(srv, "bench/rows", {"data/train-00000-of-00001.parquet": _parquet_bytes(TAB_HEADER, train),
                                         "data/test-00000-of-00001.parquet": _parquet_bytes(TAB_HEADER, test)})
    ctx.env["HF_ENDPOINT"] = srv.base
    return Run("audit", "hf://datasets/bench/rows")


# ---- pipeline code (static linter) -------------------------------------------------------------
def _code(ctx: BuildContext, source: str) -> Run:
    repo = ctx.root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "pipeline.py").write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
    return Run("code", str(repo))


@scenario("code_fit_before_split", "code", "code", {"FIT_BEFORE_SPLIT"})
def _code_fit(ctx: BuildContext) -> Run:
    """StandardScaler fitted on the full table before train_test_split."""
    return _code(ctx, """
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        df = pd.read_csv("data.csv")
        X = df.drop(columns=["label"])
        y = df["label"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=0)
        """)


@scenario("code_norm_drift", "code", "code", {"TRAIN_EVAL_NORM_DRIFT"})
def _code_norm(ctx: BuildContext) -> Run:
    """Validation transforms normalize with different mean/std than training."""
    return _code(ctx, """
        import torchvision.transforms as T

        train_tf = T.Compose([
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        val_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
        """)


@scenario("code_random_aug_in_eval", "code", "code", {"RANDOM_AUG_IN_EVAL"})
def _code_aug(ctx: BuildContext) -> Run:
    """A random horizontal flip inside the validation pipeline."""
    return _code(ctx, """
        import torchvision.transforms as T

        MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
        val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.RandomHorizontalFlip(), T.ToTensor(),
                            T.Normalize(MEAN, STD)])
        """)


@scenario("code_eval_shuffle", "code", "code", {"EVAL_SHUFFLE_OR_TRAIN_UNSHUFFLED"})
def _code_shuffle(ctx: BuildContext) -> Run:
    """The validation DataLoader shuffles."""
    return _code(ctx, """
        from torch.utils.data import DataLoader

        from mydata import ImageDataset

        train_ds = ImageDataset("train")
        val_ds = ImageDataset("val")
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=True)
        """)


@scenario("code_unseeded_workers", "code", "code", {"UNSEEDED_DATALOADER_WORKERS"})
def _code_workers(ctx: BuildContext) -> Run:
    """Four workers copy one constant-seeded dataset RNG; no worker_init_fn."""
    return _code(ctx, """
        import numpy as np
        from torch.utils.data import DataLoader, Dataset


        class AugDataset(Dataset):
            def __init__(self, n):
                self.n = n
                self.rng = np.random.default_rng(0)

            def __len__(self):
                return self.n

            def __getitem__(self, i):
                return self.rng.random(3) + i


        train_loader = DataLoader(AugDataset(100), batch_size=8, shuffle=True, num_workers=4)
        """)


@scenario("code_drop_last_eval", "code", "code", {"DROP_LAST_EVAL_DATA"})
def _code_drop_last(ctx: BuildContext) -> Run:
    """drop_last=True on the validation DataLoader."""
    return _code(ctx, """
        from torch.utils.data import DataLoader

        from mydata import ImageDataset

        train_loader = DataLoader(ImageDataset("train"), batch_size=32, shuffle=True, drop_last=True)
        val_loader = DataLoader(ImageDataset("val"), batch_size=64, shuffle=False, drop_last=True)
        """)


@scenario("code_target_leak", "code", "code", {"TARGET_LEAK_FEATURE_COL"})
def _code_target(ctx: BuildContext) -> Run:
    """The target column stays among the feature columns."""
    return _code(ctx, """
        import pandas as pd

        df = pd.read_csv("customers.csv")
        y = df["churn"]
        X = df.drop(columns=["customer_id"])
        """)


# ---- live loader probe (numpy loaders, run in the probe subprocess) ----------------------------
LOADERS_SOURCE = '''\
"""Numpy DataLoader stand-ins written by `datagate benchmark`."""

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


class ArrayLoader:
    def __init__(self, batches=6, seed=0, normalize=1, scale=1.0, dtype="float32", nan_batch=None, seeded=True):
        self.batches, self.seed, self.normalize, self.scale = batches, seed, normalize, scale
        self.dtype, self.nan_batch, self.seeded = dtype, nan_batch, seeded

    def __iter__(self):
        rng = np.random.default_rng(self.seed if self.seeded else None)
        for b in range(self.batches):
            x = rng.random((8, 3, 16, 16)) * self.scale
            for _ in range(self.normalize):
                x = (x - MEAN) / STD
            x = x.astype(self.dtype)
            if b == self.nan_batch:
                x[3, 1, 4, 4] = np.nan
            yield x, rng.integers(0, 3, 8)


def get_loaders():
    return {name: ArrayLoader(**kwargs) for name, kwargs in CONFIG.items()}
'''


def _loaders(ctx: BuildContext, train: dict[str, Any], val: dict[str, Any]) -> Run:
    ctx.root.mkdir(parents=True, exist_ok=True)
    config = repr({"train": train, "val": {"seed": 1, **val}})  # a Python literal (True/None, not JSON)
    (ctx.root / "bench_loaders.py").write_text(LOADERS_SOURCE + f"\nCONFIG = {config}\n", encoding="utf-8")
    return Run("probe", "bench_loaders:get_loaders", pythonpath=[str(ctx.root)])


@scenario("probe_nan_batch", "probe", "loader", {"PROBE_NAN_INF_BATCH"})
def _probe_nan(ctx: BuildContext) -> Run:
    """The third validation batch contains a NaN."""
    return _loaders(ctx, {}, {"nan_batch": 2})


@scenario("probe_unnormalized_input", "probe", "loader", {"PROBE_UNNORMALIZED_INPUT"})
def _probe_255(ctx: BuildContext) -> Run:
    """Float inputs still on the 0-255 pixel scale."""
    return _loaders(ctx, {"normalize": 0, "scale": 255.0}, {"normalize": 0, "scale": 255.0})


@scenario("probe_double_normalized", "probe", "loader", {"PROBE_DOUBLE_NORMALIZED"},
          allowed={"PROBE_TRAIN_VAL_RANGE_DRIFT"})
def _probe_double(ctx: BuildContext) -> Run:
    """Validation tensors are ImageNet-normalized twice."""
    return _loaders(ctx, {}, {"normalize": 2})


@scenario("probe_nondeterministic_eval", "probe", "loader", {"PROBE_EVAL_NONDETERMINISTIC"})
def _probe_nondet(ctx: BuildContext) -> Run:
    """The validation loader draws from an unseeded RNG on every pass."""
    return _loaders(ctx, {}, {"seeded": False})


@scenario("probe_dtype_mismatch", "probe", "loader", {"PROBE_DTYPE_MISMATCH"})
def _probe_dtype(ctx: BuildContext) -> Run:
    """Training yields float32, validation float64."""
    return _loaders(ctx, {}, {"dtype": "float64"})


# ---- benign controls ---------------------------------------------------------------------------
@scenario("benign_clean_images", "benign", "image")
def _benign_images(ctx: BuildContext) -> Run:
    """Distinct images in balanced class folders."""
    make_image_leak(ctx.root, ctx.seed, buggy=False)
    return Run("audit", str(ctx.root))


@scenario("benign_clean_text", "benign", "text")
def _benign_text(ctx: BuildContext) -> Run:
    """Distinct documents; a few short template answers repeat inside training."""
    make_text_leak(ctx.root, ctx.seed, buggy=False)
    return Run("audit", str(ctx.root))


@scenario("benign_repeated_short_answers", "benign", "text")
def _benign_short(ctx: BuildContext) -> Run:
    """Short answers ('yes', 'no') repeat across splits with consistent labels."""
    vocab = vocabulary(ctx.seed)
    train = _texts(ctx.rng, vocab, 120, "tr")
    test = _texts(ctx.rng, vocab, 30, "te")
    train += [{"id": f"tr-yes{i}", "text": "yes", "label": "pos"} for i in range(8)]
    train += [{"id": f"tr-no{i}", "text": "no", "label": "neg"} for i in range(6)]
    test += [{"id": f"te-yes{i}", "text": "yes", "label": "pos"} for i in range(3)]
    test += [{"id": f"te-no{i}", "text": "no", "label": "neg"} for i in range(2)]
    _write_jsonl(ctx.root / "train.jsonl", train)
    _write_jsonl(ctx.root / "test.jsonl", test)
    return Run("audit", str(ctx.root))


@scenario("benign_entity_within_split", "benign", "tabular", forbidden={"GROUP_OVERLAP"})
def _benign_group(ctx: BuildContext) -> Run:
    """Users have many rows, but each user lives in exactly one split."""
    make_group(ctx.root, ctx.seed, buggy=False)
    return Run("audit", str(ctx.root))


@scenario("benign_balanced_tabular", "benign", "tabular")
def _benign_tabular(ctx: BuildContext) -> Run:
    """Balanced labels, consistent schema, no shared rows."""
    _tabular(ctx.root, ctx.rng)
    return Run("audit", str(ctx.root))


@scenario("benign_clean_time_split", "benign", "timeseries", forbidden={"TEMPORAL_OVERLAP"})
def _benign_time(ctx: BuildContext) -> Run:
    """Validation readings all come after the training period."""
    make_temporal(ctx.root, ctx.seed, buggy=False)
    return Run("audit", str(ctx.root))


@scenario("benign_window_gap", "benign", "timeseries", forbidden={"TEMPORAL_WINDOW_OVERLAP", "TEMPORAL_OVERLAP"})
def _benign_windows(ctx: BuildContext) -> Run:
    """Sliding windows with a 14-day embargo between the last training and first test window."""
    _write_csv(ctx.root / "train.csv", WINDOW_HEADER, _windows(ctx.rng, 0, 100))
    _write_csv(ctx.root / "test.csv", WINDOW_HEADER, _windows(ctx.rng, 297 + 14 + 14, 30))
    return Run("audit", str(ctx.root), WINDOW_CONFIG)


@scenario("benign_train_only_augmentation", "benign", "code", forbidden=CODE_RULES)
def _benign_code(ctx: BuildContext) -> Run:
    """Random augmentation only in training, matching eval preprocessing, seeded workers."""
    return _code(ctx, """
        import random

        import numpy as np
        import torch
        import torchvision.transforms as T
        from torch.utils.data import DataLoader, Dataset

        MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2),
                              T.ToTensor(), T.Normalize(MEAN, STD)])
        val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


        def seed_worker(worker_id):
            seed = torch.initial_seed() % 2**32
            np.random.seed(seed)
            random.seed(seed)


        class Images(Dataset):
            def __init__(self, split, transform):
                self.split, self.transform = split, transform

            def __len__(self):
                return 100

            def __getitem__(self, i):
                return self.transform(np.random.rand(256, 256, 3)), i % 2


        train_loader = DataLoader(Images("train", train_tf), batch_size=32, shuffle=True, num_workers=4,
                                  worker_init_fn=seed_worker)
        val_loader = DataLoader(Images("val", val_tf), batch_size=64, shuffle=False, num_workers=4,
                                worker_init_fn=seed_worker)
        """)


@scenario("benign_clean_loaders", "benign", "loader")
def _benign_loaders(ctx: BuildContext) -> Run:
    """Normalized float32 batches, same dtype and range in both loaders, deterministic eval."""
    return _loaders(ctx, {}, {})


@scenario("benign_remote_stratified_zip", "benign", "archive", remote=True, forbidden={"REMOTE_SAMPLING_SKEW"})
def _benign_zip(ctx: BuildContext) -> Run:
    """A class-sorted remote ZIP read over Range with a 30-sample budget (stratified, so no skew)."""
    data = _image_archive(ctx.rng, "zip", (("train", 40), ("val", 10)))
    return Run("audit", ctx.server().add("/data/sorted.zip", data), {"remote": {"max_samples": 30}})
