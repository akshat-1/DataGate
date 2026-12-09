"""Turn the profiler's timing summary into metrics and LOADER_* findings."""

from __future__ import annotations

import statistics
from typing import Any

from datagate.core.findings import make_finding
from datagate.core.models import Finding, Scope, Severity
from datagate.profiler.hints import hint_text, suggest

BUSY_MS = 20.0              # with no --step-ms: data time per batch worth worrying about
STALL_FRACTION = 0.25       # with --step-ms: share of the step spent waiting on data
IO_FRACTION = 0.5           # wall time not spent on CPU inside __getitem__
TRANSFORM_SHARE = 0.6
COLLATE_SHARE = 0.3
COLLATE_MIN_MS = 5.0
SPIKE_MIN_S = 0.05
SLOW_STARTUP_S = 0.5
MEM_GROWTH_MB = 64.0
MEM_GROWTH_R2 = 0.7
MEM_EPOCH_HIGH_MB = 2048.0
MB = 1024 * 1024


def _fit(points: list[list[int]] | list[tuple[int, int]]) -> tuple[float, float]:
    """Least-squares slope (bytes per sample) and r² of RSS against samples served."""
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 0.0
    return slope, r2


def metrics(prof: dict[str, Any]) -> dict[str, Any]:
    lat = list(prof.get("latencies") or [])
    steady = lat[1:] if len(lat) > 1 else lat
    m: dict[str, Any] = {"batches": len(lat), "samples": prof.get("samples", 0)}
    step_s = float(prof.get("step_ms") or 0.0) / 1000.0
    m["step_s"] = step_s
    data_s = max(1e-9, float(prof.get("seconds") or 0.0) - step_s * len(lat))
    m["samples_per_s"] = round(m["samples"] / data_s, 2) if m["samples"] else 0.0
    m["first_batch_s"] = round(lat[0], 4) if lat else None
    med = statistics.median(steady) if steady else 0.0
    m["steady_median_ms"] = round(med * 1000, 3)
    m["data_ms_per_batch"] = round(statistics.fmean(steady) * 1000, 3) if steady else 0.0
    if step_s > 0 and steady:
        m["stall_fraction"] = round(sum(steady) / (sum(steady) + step_s * len(steady)), 4)
    mad = statistics.median([abs(v - med) for v in steady]) if steady else 0.0
    limit = max(med + 5 * mad, 3 * med, SPIKE_MIN_S)
    spikes = [v for v in steady if v > limit]
    m["spikes"] = len(spikes)
    m["spike_max_ms"] = round(max(spikes) * 1000, 1) if spikes else None
    cfg = prof.get("config") or {}
    m["slow_startup"] = bool(lat and lat[0] >= SLOW_STARTUP_S and lat[0] >= 10 * max(med, 1e-3)
                             and int(cfg.get("num_workers") or 0) > 0 and not cfg.get("persistent_workers"))
    s = prof.get("sample") or {}
    if s.get("n"):
        wall = max(s["wall"], 1e-12)
        m["sample_ms"] = round(1000 * s["wall"] / s["n"], 4)
        m["io_fraction"] = round(min(1.0, max(0.0, 1.0 - s["cpu"] / wall)), 4)
        m["transform_share"] = round(min(1.0, s["tf"] / wall), 4)
        c = prof.get("collate") or {}
        per_batch_samples = m["samples"] / max(1, len(lat))
        collate_ms = 1000 * c.get("wall", 0.0) / max(1, c.get("n", 0)) if c.get("n") else 0.0
        m["collate_ms_per_batch"] = round(collate_ms, 4)
        m["collate_share"] = round(c.get("wall", 0.0) / (s["wall"] + c.get("wall", 0.0)), 4) if c.get("n") else 0.0
        m["batch_cost_s"] = round((s["wall"] / s["n"]) * per_batch_samples + collate_ms / 1000, 6)
    growth = {}
    for key, pts in (prof.get("rss") or {}).items():
        if len(pts) < 4:
            continue
        slope, r2 = _fit(pts)
        span = pts[-1][0] - pts[0][0]
        growth[key] = {"growth_mb": round(slope * span / MB, 2), "r2": round(r2, 3),
                       "mb_per_1k_samples": round(slope * 1000 / MB, 3),
                       "start_mb": round(pts[0][1] / MB, 1), "end_mb": round(pts[-1][1] / MB, 1)}
    m["rss"] = growth
    if step_s > 0:
        m["data_bound"] = m.get("stall_fraction", 0.0) > STALL_FRACTION
    else:
        m["data_bound"] = m["data_ms_per_batch"] >= BUSY_MS
    return m


def _f(rule: str, name: str, summary: str, details: dict[str, Any], fix: str | None = None,
       severity: Severity | None = None) -> Finding:
    return make_finding(rule, summary, affected_count=1, details=details, severity=severity, fix=fix,
                        scope=Scope(splits=(name,), column="profile"))


def loader_findings(prof: dict[str, Any], cpu_count: int, cuda_available: bool,
                    allow_gpu: bool) -> list[Finding]:
    name = prof.get("name", "loader")
    cfg = prof.get("config") or {}
    m = metrics(prof)
    hints = suggest(m, cfg, cpu_count, cuda_available, allow_gpu, prof.get("sweep"))
    hint = hint_text(hints)
    workers = int(cfg.get("num_workers") or 0)
    base = {"metrics": m, "config": cfg, "hints": hints}
    out: list[Finding] = []
    if prof.get("error") or not m["batches"]:
        return out  # the probe reports loader errors / empty loaders
    if m["data_bound"]:
        stall = m.get("stall_fraction")
        why = (f"the training step waits on data {stall:.0%} of the time (simulated {m['step_s'] * 1000:.0f} ms step)"
               if stall is not None else f"each batch takes {m['data_ms_per_batch']:.0f} ms to produce")
        sev = Severity.HIGH if (stall or 0) > 0.6 else None
        out.append(_f("LOADER_WORKER_STARVATION", name,
                      f"loader '{name}' cannot keep up: {why} with num_workers={workers}", base,
                      fix=(f"Try {hint}." if hint else None), severity=sev))
        if m.get("io_fraction", 0) >= IO_FRACTION and m.get("sample_ms") is not None:
            out.append(_f("LOADER_IO_BOUND", name,
                          f"loader '{name}' is I/O-bound: {m['io_fraction']:.0%} of __getitem__ time is waiting "
                          f"(not CPU), {m['sample_ms']:.1f} ms per sample", base))
        elif m.get("transform_share", 0) >= TRANSFORM_SHARE:
            out.append(_f("LOADER_TRANSFORM_BOUND", name,
                          f"loader '{name}' is transform-bound: {m['transform_share']:.0%} of sample time is "
                          "spent in dataset.transform", base))
    if m.get("collate_share", 0) >= COLLATE_SHARE and m.get("collate_ms_per_batch", 0) >= COLLATE_MIN_MS:
        out.append(_f("LOADER_COLLATE_OVERHEAD", name,
                      f"collate_fn of '{name}' takes {m['collate_ms_per_batch']:.1f} ms per batch "
                      f"({m['collate_share']:.0%} of data time)", base))
    if m["spikes"] >= 2 and m["batches"] >= 8:
        out.append(_f("LOADER_BATCH_SPIKES", name,
                      f"loader '{name}' had {m['spikes']} slow batches (up to {m['spike_max_ms']:.0f} ms vs a "
                      f"{m['steady_median_ms']:.1f} ms median)", base,
                      fix=(f"Smooth delivery with {hint}; look for occasional slow files or cache misses."
                           if "prefetch_factor" in hints else None)))
    for key, g in sorted(m["rss"].items()):
        if g["growth_mb"] >= MEM_GROWTH_MB and g["r2"] >= MEM_GROWTH_R2:
            n = cfg.get("dataset_len")
            per_epoch = g["mb_per_1k_samples"] * (n / max(1, workers)) / 1000 if n else None
            sev = Severity.HIGH if per_epoch and per_epoch >= MEM_EPOCH_HIGH_MB else None
            extra = f"; about {per_epoch:.0f} MB per worker per epoch" if per_epoch else ""
            out.append(_f("LOADER_WORKER_MEMORY_GROWTH", name,
                          f"{key} of '{name}' grew {g['growth_mb']:.0f} MB while serving samples "
                          f"({g['start_mb']:.0f} -> {g['end_mb']:.0f} MB{extra})",
                          {**base, "process": key, "epoch_growth_mb": per_epoch}, severity=sev))
            break
    if m["slow_startup"]:
        out.append(_f("LOADER_SLOW_STARTUP", name,
                      f"first batch of '{name}' took {m['first_batch_s']:.2f} s vs {m['steady_median_ms']:.1f} ms "
                      "per batch afterwards (workers restart every epoch)", base))
    sweep = prof.get("sweep")
    tput = f"{m['samples_per_s']:.0f} samples/s, {m['data_ms_per_batch']:.1f} ms/batch"
    sweep_txt = ""
    if sweep:
        sweep_txt = "; sweep " + ", ".join(
            f"{s['num_workers']}w={s['samples_per_s']:.0f}/s" if s.get("samples_per_s") else f"{s['num_workers']}w=error"
            for s in sweep)
    out.append(_f("LOADER_PROFILE_SUMMARY", name,
                  f"profile of '{name}' (num_workers={workers}): {tput}{sweep_txt}"
                  + (f"; suggested {hint}" if hint else ""), {**base, "sweep": sweep}))
    return out


def profile_findings(raw: dict[str, Any], allow_gpu: bool = False) -> list[Finding]:
    out: list[Finding] = []
    for prof in raw.get("loaders", []):
        out += loader_findings(prof, int(raw.get("cpu_count") or 1), bool(raw.get("cuda_available")), allow_gpu)
    return out
