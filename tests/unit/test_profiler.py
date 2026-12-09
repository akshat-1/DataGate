"""Profiler analysis on synthetic timing summaries (no user code, no subprocess)."""

from __future__ import annotations

from datagate.profiler.analyze import metrics, profile_findings
from datagate.profiler.hints import suggest, sweep_knee


def _prof(lat, *, wall=0.0, cpu=0.0, tf=0.0, n=0, collate=(0, 0.0), step_ms=0.0, workers=0, rss=None,
          persistent=False, **cfg):
    return {"name": "train", "role": "train", "latencies": lat, "samples": 8 * len(lat), "seconds": sum(lat),
            "step_ms": step_ms, "error": None,
            "config": {"torch": True, "num_workers": workers, "persistent_workers": persistent,
                       "batch_size": 8, "dataset_len": 1000, **cfg},
            "sample": {"n": n, "wall": wall, "cpu": cpu, "tf": tf, "max": 0, "median": 0},
            "collate": {"n": collate[0], "wall": collate[1]}, "rss": rss or {}}


def _rules(prof, cpus=8):
    return {f.rule_code for f in profile_findings({"loaders": [prof], "cpu_count": cpus})}


def test_fast_loader_only_summary():
    assert _rules(_prof([0.001] * 20, wall=0.01, cpu=0.01, n=160)) == {"LOADER_PROFILE_SUMMARY"}


def test_io_bound_starvation():
    p = _prof([0.04] * 20, wall=0.8, cpu=0.02, n=160)
    assert {"LOADER_WORKER_STARVATION", "LOADER_IO_BOUND"} <= _rules(p)
    assert "LOADER_TRANSFORM_BOUND" not in _rules(p)


def test_transform_bound():
    p = _prof([0.03] * 20, wall=0.6, cpu=0.6, tf=0.55, n=160)
    assert {"LOADER_WORKER_STARVATION", "LOADER_TRANSFORM_BOUND"} <= _rules(p)


def test_stall_fraction_with_step():
    m = metrics(_prof([0.03] * 11, step_ms=10.0))
    assert abs(m["stall_fraction"] - 0.75) < 1e-6 and m["data_bound"]
    m = metrics(_prof([0.001] * 11, step_ms=10.0))
    assert not m["data_bound"]


def test_collate_spikes_startup():
    p = _prof([2.0] + [0.01] * 9 + [0.4] + [0.01] * 9 + [0.5], wall=0.05, cpu=0.05, n=168,
              collate=(21, 0.2), workers=2)
    assert {"LOADER_COLLATE_OVERHEAD", "LOADER_BATCH_SPIKES", "LOADER_SLOW_STARTUP"} <= _rules(p)
    assert "LOADER_SLOW_STARTUP" not in _rules({**p, "config": {**p["config"], "persistent_workers": True}})


def test_memory_growth_needs_steady_trend():
    mb = 1 << 20
    grow = {"worker0": [(i * 10, 300 * mb + i * 10 * mb) for i in range(10)]}
    flat = {"worker0": [(i * 10, 300 * mb + (i % 2) * mb) for i in range(10)]}
    assert "LOADER_WORKER_MEMORY_GROWTH" in _rules(_prof([0.001] * 10, rss=grow, workers=1))
    assert "LOADER_WORKER_MEMORY_GROWTH" not in _rules(_prof([0.001] * 10, rss=flat, workers=1))


def test_hints_and_sweep_knee():
    sweep = [{"num_workers": 0, "samples_per_s": 100}, {"num_workers": 2, "samples_per_s": 380},
             {"num_workers": 4, "samples_per_s": 400}, {"num_workers": 8, "samples_per_s": 405}]
    assert sweep_knee(sweep) == 2
    m = metrics(_prof([0.05] * 10, wall=0.5, cpu=0.5, n=80, step_ms=10.0))
    h = suggest(m, {"num_workers": 0}, cpu_count=4, cuda_available=False, allow_gpu=False)
    assert h["num_workers"] == 3  # capped at cpus-1 for CPU-bound work
    assert "pin_memory" not in h
    assert suggest(m, {}, 4, cuda_available=True, allow_gpu=True)["pin_memory"] is True
