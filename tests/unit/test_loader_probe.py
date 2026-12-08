"""Loader probe: batch normalization, streaming stats, rules, and the subprocess runner (numpy loaders only)."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

import datagate
from datagate.checks.loader_probe import run_probe
from datagate.checks.loader_probe.batch import split_batch
from datagate.checks.loader_probe.rules import probe_findings
from datagate.checks.loader_probe.runner import collect, name_loaders
from datagate.checks.loader_probe.stats import ArrayStats

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class Loader:
    """Re-iterable numpy loader; `make(rng, batch_index, pass_index) -> batch`."""

    def __init__(self, n, make, seed=0):
        self.n, self.make, self.seed, self.passes = n, make, seed, 0

    def __iter__(self):
        self.passes += 1
        rng = np.random.default_rng(self.seed)
        for i in range(self.n):
            yield self.make(rng, i, self.passes)


def images(norm_times=1, scale=1.0, shape=(8, 3, 16, 16), dtype=np.float32):
    def make(rng, i, p):
        x = rng.random(shape, dtype=np.float32) * scale
        for _ in range(norm_times):
            x = (x - MEAN) / STD
        return x.astype(dtype), rng.integers(0, 4, shape[0])
    return make


def rules(loaders, **kw):
    return sorted(f.rule_code for f in probe_findings(collect(name_loaders(loaders), **kw)))


def test_split_batch_layouts():
    x, y = np.zeros((4, 3)), np.arange(4)
    assert split_batch((x, y))[0] is x and split_batch((x, y))[1] is y
    a, b, layout = split_batch({"pixel_values": x, "labels": y, "meta": "s"})
    assert a is x and b is y and "pixel_values" in layout
    a, b, _ = split_batch({"input_ids": x})
    assert a is x and b is None
    a, b, _ = split_batch(x)
    assert a is x and b is None
    a, b, _ = split_batch([[np.zeros(2), np.ones(2)], [0, 1]])  # list of per-sample arrays + list of ints
    assert a.shape == (2, 2) and list(b) == [0, 1]
    a, b, _ = split_batch(({"x": x}, y))
    assert a is x and b is y


def test_array_stats_channels_nchw_and_nhwc():
    rng = np.random.default_rng(0)
    for shape, axis in (((16, 3, 8, 8), 1), ((16, 8, 8, 3), 3)):
        x = rng.random(shape) + np.arange(3).reshape([3 if i == axis else 1 for i in range(4)])
        s = ArrayStats()
        s.update(x)
        out = s.summary()
        assert np.allclose(out["channel_mean"], [0.5, 1.5, 2.5], atol=0.05)
        assert out["shapes"] == [list(shape[1:])]
    lab = ArrayStats()
    lab.update(np.array([0, 1, -100, 2]), labels=True)
    assert lab.summary()["unique"] == [-100.0, 0.0, 1.0, 2.0] and lab.summary()["negatives"] == [-100.0]


def test_clean_loaders_have_no_findings():
    assert rules({"train": Loader(5, images()), "val": Loader(3, images(), seed=1)}) == []


def test_double_normalized_and_nan():
    def nan_val(rng, i, p):
        x, y = images(norm_times=2)(rng, i, p)
        if i == 1:
            x[0, 0, 0, 0] = np.inf
        return x, y
    got = rules({"train": Loader(5, images()), "val": Loader(3, nan_val, seed=1)})
    assert got == ["PROBE_DOUBLE_NORMALIZED", "PROBE_NAN_INF_BATCH"]


def test_unnormalized_uint8_and_dtype_mismatch():
    assert rules({"train": Loader(3, images(norm_times=0, scale=255.0))}) == ["PROBE_UNNORMALIZED_INPUT"]
    got = rules({"train": Loader(3, images(norm_times=0, scale=255.0, dtype=np.uint8)),
                 "val": Loader(3, images(norm_times=0, scale=255.0, dtype=np.uint8))})
    assert got == ["PROBE_UINT8_INPUT", "PROBE_UINT8_INPUT"]
    got = rules({"train": Loader(3, images()), "val": Loader(3, images(dtype=np.float64))})
    assert got == ["PROBE_DTYPE_MISMATCH"]


def test_shapes_labels_and_ignore_index():
    def varying(rng, i, p):
        return rng.random((4, 3, 8 + i, 8), dtype=np.float32), rng.integers(0, 3, 4)
    assert rules({"train": Loader(3, varying)}) == ["PROBE_SHAPE_INCONSISTENT"]

    def tokens(rng, i, p):  # variable sequence lengths of token ids are normal
        return {"input_ids": rng.integers(0, 100, (4, 10 + i)), "labels": rng.integers(0, 2, 4)}
    assert rules({"train": Loader(3, tokens), "val": Loader(2, tokens)}) == []

    def bad_labels(rng, i, p):
        return rng.random((4, 3, 8, 8), dtype=np.float32), np.array([0, 1, 7, -1])

    def ignore_labels(rng, i, p):
        return rng.random((4, 3, 8, 8), dtype=np.float32), np.array([0, 1, 2, -100])

    def train_labels(rng, i, p):
        return rng.random((4, 3, 8, 8), dtype=np.float32), np.array([0, 1, 2, 3])
    got = rules({"train": Loader(3, train_labels), "val": Loader(2, bad_labels)})
    assert got == ["PROBE_LABEL_RANGE", "PROBE_LABEL_RANGE"]  # negative label + outside train range
    assert rules({"train": Loader(3, train_labels), "val": Loader(2, ignore_labels)}) == []
    got = rules({"train": Loader(3, train_labels),
                 "val": Loader(2, lambda r, i, p: (r.random((4, 3, 8, 8), dtype=np.float32), np.ones((4, 3, 9, 9))))})
    assert "PROBE_TRAIN_VAL_SHAPE_MISMATCH" not in got  # label shape is irrelevant
    got = rules({"train": Loader(3, train_labels),
                 "val": Loader(2, lambda r, i, p: (r.random((4, 3, 9, 9), dtype=np.float32), np.array([0, 1, 2, 3])))})
    assert got == ["PROBE_TRAIN_VAL_SHAPE_MISMATCH"]


def test_empty_error_and_nondeterministic():
    def boom(rng, i, p):
        if i == 2:
            raise ValueError("bad sample 2")
        return images()(rng, i, p)
    res = collect(name_loaders({"train": Loader(5, boom), "val": Loader(0, images())}))
    found = {f.rule_code: f for f in probe_findings(res)}
    assert set(found) == {"PROBE_LOADER_ERROR", "PROBE_EMPTY_LOADER"}
    assert "bad sample 2" in found["PROBE_LOADER_ERROR"].summary
    assert found["PROBE_LOADER_ERROR"].details["batches_before_error"] == 2

    def reshuffled(rng, i, p):
        x, y = images()(np.random.default_rng(p * 100 + i), i, p)
        return x, y
    assert rules({"train": Loader(5, images()), "val": Loader(4, reshuffled)}) == ["PROBE_EVAL_NONDETERMINISTIC"]


def test_roles_from_names_and_positions():
    res = collect(name_loaders((Loader(2, images()), Loader(2, images()))))
    assert [(ld["name"], ld["role"]) for ld in res["loaders"]] == [("train", "train"), ("val", "eval")]
    res = collect(name_loaders({"holdout": Loader(1, images()), "fit_loader": Loader(1, images())}))
    assert [ld["role"] for ld in res["loaders"]] == ["eval", "train"]


def test_in_process_helper_returns_report():
    report = datagate.probe_loaders(Loader(3, images()), Loader(3, images(norm_times=2), seed=2))
    assert report.coverage_badge.value == "Code Only"
    assert [f.rule_code for f in report.findings] == ["PROBE_DOUBLE_NORMALIZED"]
    assert report.exit_code == 0  # HIGH < CRITICAL (default fail_on)


@pytest.fixture
def user_module(tmp_path):
    (tmp_path / "user_loaders_mod.py").write_text(textwrap.dedent("""
        import os, time
        import numpy as np

        def get_loaders(n=3):
            rng = np.random.default_rng(0)
            batch = (rng.random((4, 3, 8, 8), dtype=np.float32), np.arange(4))
            return [batch] * n, [batch] * 2

        def hangs():
            time.sleep(60)

        def dies():
            os._exit(7)

        def cuda_hidden():
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", os.environ.get("CUDA_VISIBLE_DEVICES")
            return {"train": [np.zeros((2, 2), np.float32)]}
    """))
    return str(tmp_path)


def test_subprocess_runner(user_module):
    res = run_probe("user_loaders_mod:get_loaders", pythonpath=[user_module], kwargs={"n": 4})
    assert res.findings == []
    assert [ld["batches"] for ld in res.raw["loaders"]] == [4, 2]
    assert run_probe("user_loaders_mod:cuda_hidden", pythonpath=[user_module]).findings == []
    f = run_probe("user_loaders_mod:dies", pythonpath=[user_module]).findings
    assert [x.rule_code for x in f] == ["PROBE_LOADER_ERROR"] and f[0].details["exit_code"] == 7
    f = run_probe("user_loaders_mod:missing", pythonpath=[user_module]).findings
    assert "AttributeError" in f[0].summary
    f = run_probe("user_loaders_mod:hangs", pythonpath=[user_module], timeout=3).findings
    assert [x.rule_code for x in f] == ["PROBE_LOADER_ERROR"] and "timed out" in f[0].summary
