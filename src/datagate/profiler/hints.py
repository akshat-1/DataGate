"""Concrete DataLoader settings derived from a profile (num_workers range, prefetch, pinning, persistence)."""

from __future__ import annotations

import math
from typing import Any

MAX_SUGGESTED_WORKERS = 16


def sweep_knee(sweep: list[dict[str, Any]] | None, tolerance: float = 0.9) -> int | None:
    """Smallest worker count reaching `tolerance` x the best measured throughput."""
    ok = [s for s in sweep or [] if s.get("samples_per_s") and not s.get("error")]
    if not ok:
        return None
    best = max(s["samples_per_s"] for s in ok)
    return min(s["num_workers"] for s in ok if s["samples_per_s"] >= tolerance * best)


def suggest(metrics: dict[str, Any], config: dict[str, Any], cpu_count: int, cuda_available: bool,
            allow_gpu: bool, sweep: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    hints: dict[str, Any] = {}
    cpus = max(1, cpu_count)
    knee = sweep_knee(sweep)
    if knee is not None:
        hints["num_workers"] = knee
        hints["num_workers_basis"] = "measured sweep (smallest setting within 10% of the best throughput)"
    elif metrics.get("batch_cost_s") and metrics.get("data_bound"):
        cap = min(MAX_SUGGESTED_WORKERS, 2 * cpus if metrics.get("io_fraction", 0) >= 0.5 else max(1, cpus - 1))
        step = metrics.get("step_s") or 0.0
        if step > 0:
            need = math.ceil(1.2 * metrics["batch_cost_s"] / step)
            lo = hi = max(1, min(cap, need))
            basis = f"per-batch production cost {metrics['batch_cost_s'] * 1000:.0f} ms vs a {step * 1000:.0f} ms step"
        else:
            lo, hi = min(cap, 2), cap
            basis = f"{cpus} CPU cores" + (" (I/O-bound: more workers than cores can help)"
                                           if metrics.get("io_fraction", 0) >= 0.5 else "")
        hints["num_workers"] = lo if lo == hi else f"{lo}-{hi}"
        hints["num_workers_basis"] = basis
    workers = int(config.get("num_workers") or 0)
    if metrics.get("spikes", 0) >= 2 and workers > 0:
        hints["prefetch_factor"] = max(4, int(config.get("prefetch_factor") or 2) * 2)
    if metrics.get("slow_startup") and workers > 0 and not config.get("persistent_workers"):
        hints["persistent_workers"] = True
    if cuda_available and allow_gpu and not config.get("pin_memory"):
        hints["pin_memory"] = True
    return hints


def hint_text(hints: dict[str, Any]) -> str:
    parts = [f"{k}={v}" for k, v in hints.items() if not k.endswith("_basis")]
    return ", ".join(parts)
