"""Run benchmark scenarios in isolated subprocesses and score them into scorecard.json / scorecard.md.

Everything a run decides (rules found, recall, false positives) sits outside the `perf` block and is reproducible:
the same seed gives byte-identical JSON once `perf` and `diagnostics` are removed. Workers get a private HOME and no
credential or endpoint variables, so the user's tokens, config files and caches never leak into a run.
"""

from __future__ import annotations

import fnmatch
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datagate
from datagate._launch import module_command
from datagate.bench.scenarios import CATEGORIES, SCENARIOS, Scenario

SCHEMA = "datagate.scorecard/1"
STRIP_ENV_PREFIXES = ("HF_", "HUGGING", "KAGGLE_", "GOOGLE_", "GCLOUD", "CLOUDSDK_", "AWS_", "AZURE_", "DATAGATE_")
HIGH = {"HIGH", "CRITICAL"}


@dataclass
class Outcome:
    scenario: Scenario
    raw: dict[str, Any]
    wall_seconds: float

    @property
    def found(self) -> dict[str, str]:
        return dict(self.raw.get("found") or {})

    @property
    def codes(self) -> set[str]:
        err = self.raw.get("error")
        return set(self.found) | ({f"error:{err}"} if err else set())


def select(only: Sequence[str] | None) -> list[Scenario]:
    """Scenarios whose name or category matches any glob in `only` (all when empty)."""
    if not only:
        return list(SCENARIOS)
    pats = [p.strip() for item in only for p in item.split(",") if p.strip()]
    return [s for s in SCENARIOS if any(fnmatch.fnmatchcase(s.name, p) or s.category == p for p in pats)]


def worker_env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(STRIP_ENV_PREFIXES)}
    pkg_root = str(Path(datagate.__file__).resolve().parents[1])
    env.update({
        "HOME": str(home), "USERPROFILE": str(home), "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_CONFIG_HOME": str(home / ".config"), "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join(p for p in (pkg_root, env.get("PYTHONPATH", "")) if p),
    })
    return env


def _run_one(scenario: Scenario, work_root: Path, seed: int, timeout: float, keep_work: bool,
             reports_dir: Path) -> Outcome:
    workdir = work_root / scenario.name
    shutil.rmtree(workdir, ignore_errors=True)
    (workdir / "home").mkdir(parents=True)
    cmd = [*module_command("datagate.bench.worker"), scenario.name, str(workdir), str(seed)]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=workdir, env=worker_env(workdir / "home"), capture_output=True, text=True,
                              timeout=timeout, check=False)
        tail = (proc.stderr or "")[-2000:]
    except subprocess.TimeoutExpired:
        proc, tail = None, f"timed out after {timeout:.0f} s"
    wall = round(time.perf_counter() - t0, 3)
    result_path = workdir / "result.json"
    if result_path.is_file():
        raw = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        reason = "timeout" if proc is None else f"exit {proc.returncode}"
        raw = {"name": scenario.name, "found": {}, "error": f"crash:worker {reason}", "samples": 0,
               "diagnostics": tail}
    report = workdir / "report.json"
    if report.is_file():
        shutil.copyfile(report, reports_dir / f"{scenario.name}.json")
    if not keep_work:
        shutil.rmtree(workdir, ignore_errors=True)
    return Outcome(scenario, raw, wall)


def _out_of_memory(outcome: Outcome) -> bool:
    error = str(outcome.raw.get("error") or "")
    return error.startswith("crash:") and ("MemoryError" in error or "MemoryError" in str(outcome.raw.get("diagnostics")))


def score(outcome: Outcome) -> dict[str, Any]:
    """The deterministic record of one scenario."""
    sc = outcome.scenario
    found, codes = outcome.found, outcome.codes
    high = sorted(r for r, sev in found.items() if sev in HIGH)
    missed = sorted(sc.expected - codes)
    if sc.benign:
        flagged = sorted(set(high) | (sc.forbidden & codes) | {c for c in codes if c.startswith("error:")})
        passed = not flagged
        extra = flagged
    else:
        extra = sorted(set(high) - sc.expected - sc.allowed)
        passed = not missed and not extra
    return {
        "name": sc.name, "category": sc.category, "modality": sc.modality, "benign": sc.benign, "remote": sc.remote,
        "description": sc.description, "expected": sorted(sc.expected), "found": dict(sorted(found.items())),
        "error": outcome.raw.get("error"), "missed": missed, "unexpected": extra, "passed": passed,
        "samples": int(outcome.raw.get("samples") or 0),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    seeded = [r for r in records if not r["benign"]]
    benign = [r for r in records if r["benign"]]
    per_rule: dict[str, list[int]] = {}
    for r in seeded:
        for code in r["expected"]:
            hit = per_rule.setdefault(code, [0, 0])
            hit[0] += 1
            hit[1] += code not in r["missed"]
    expected_total = sum(v[0] for v in per_rule.values())
    found_total = sum(v[1] for v in per_rule.values())
    flagged = [r["name"] for r in benign if r["unexpected"]]
    cats = Counter(r["category"] for r in records)
    passed = Counter(r["category"] for r in records if r["passed"])
    return {
        "scenarios": len(records),
        "passed": sum(r["passed"] for r in records),
        "failed": [r["name"] for r in records if not r["passed"]],
        "seeded_scenarios": len(seeded),
        "benign_scenarios": len(benign),
        "recall": round(found_total / expected_total, 4) if expected_total else None,
        "expected_detections": expected_total,
        "found_detections": found_total,
        "benign_false_positive_rate": round(len(flagged) / len(benign), 4) if benign else None,
        "benign_flagged": flagged,
        "unexpected_high_in_seeded": sum(len(r["unexpected"]) for r in seeded),
        "by_category": {c: {"scenarios": cats[c], "passed": passed[c]} for c in CATEGORIES if cats[c]},
        "recall_by_rule": {code: {"scenarios": n, "found": k, "recall": round(k / n, 4)}
                           for code, (n, k) in sorted(per_rule.items())},
    }


def run_benchmark(out_dir: Path, *, seed: int = 0, only: Sequence[str] | None = None, jobs: int = 1,
                  timeout: float = 300.0, keep_work: bool = False,
                  progress: Callable[[int, int, Outcome], None] | None = None) -> dict[str, Any]:
    scenarios = select(only)
    if not scenarios:
        raise ValueError(f"no scenario matches {list(only or [])}")
    out_dir = out_dir.resolve()  # workers run with their own cwd
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root, reports_dir = out_dir / "work", out_dir / "reports"
    reports_dir.mkdir(exist_ok=True)
    for stale in reports_dir.glob("*.json"):
        stale.unlink()
    t0 = time.perf_counter()
    outcomes: list[Outcome | None] = [None] * len(scenarios)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(_run_one, sc, work_root, seed, timeout, keep_work, reports_dir): i
                   for i, sc in enumerate(scenarios)}
        for fut in as_completed(futures):
            i = futures[fut]
            outcomes[i] = fut.result()
            done += 1
            if progress is not None:
                progress(done, len(scenarios), outcomes[i])  # type: ignore[arg-type]
    # A worker that ran out of memory (parallel workers on a small machine, e.g. a Windows CI runner with a
    # tight commit limit) says nothing about the scenario: rerun it once, alone.
    for i, o in enumerate(outcomes):
        if o is not None and _out_of_memory(o):
            outcomes[i] = _run_one(o.scenario, work_root, seed, timeout, keep_work, reports_dir)
    if not keep_work:
        shutil.rmtree(work_root, ignore_errors=True)
    finished = [o for o in outcomes if o is not None]
    records = [score(o) for o in finished]
    card = {"schema": SCHEMA, "tool_version": datagate.__version__, "seed": seed, "summary": summarize(records),
            "scenarios": records, "diagnostics": {o.scenario.name: o.raw["diagnostics"] for o in finished
                                                  if o.raw.get("diagnostics")},
            "perf": _perf(finished, time.perf_counter() - t0, jobs)}
    (out_dir / "scorecard.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    (out_dir / "scorecard.md").write_text(to_markdown(card), encoding="utf-8")
    return card


def _perf(outcomes: list[Outcome], total: float, jobs: int) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for o in outcomes:
        audit = o.raw.get("audit_seconds")
        samples = int(o.raw.get("samples") or 0)
        rows[o.scenario.name] = {
            "wall_seconds": o.wall_seconds, "generate_seconds": o.raw.get("generate_seconds"),
            "audit_seconds": audit, "peak_rss_mb": o.raw.get("peak_rss_mb"),
            "children_peak_rss_mb": o.raw.get("children_peak_rss_mb"),
            "samples_per_second": round(samples / audit, 1) if samples and audit else None,
        }
    walls = [r["wall_seconds"] for r in rows.values()]
    rss = [r["peak_rss_mb"] for r in rows.values() if r["peak_rss_mb"] is not None]
    return {
        "total_seconds": round(total, 2), "jobs": jobs, "python": platform.python_version(),
        "platform": platform.platform(terse=True), "cpu_count": os.cpu_count(),
        "median_wall_seconds": round(statistics.median(walls), 3) if walls else None,
        "max_peak_rss_mb": max(rss) if rss else None, "scenarios": rows,
    }


def strip_volatile(card: dict[str, Any]) -> dict[str, Any]:
    """The reproducible part of a scorecard (drops `perf` and `diagnostics`)."""
    return {k: v for k, v in card.items() if k not in ("perf", "diagnostics")}


# ---- markdown ----------------------------------------------------------------------------------
def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_markdown(card: dict[str, Any]) -> str:
    s, perf = card["summary"], card["perf"]
    lines = [
        "# DataGate benchmark scorecard", "",
        f"datagate {card['tool_version']} · seed {card['seed']} · {s['scenarios']} scenarios "
        f"({s['seeded_scenarios']} seeded bugs, {s['benign_scenarios']} clean controls) · all offline", "",
        "| Metric | Value |", "|---|---|",
        f"| Scenarios passed | {s['passed']} / {s['scenarios']} |",
        f"| Recall (seeded detections found) | {_pct(s['recall'])} ({s['found_detections']}/{s['expected_detections']}) |",
        f"| Benign false-positive rate (any HIGH/CRITICAL) | {_pct(s['benign_false_positive_rate'])} "
        f"({len(s['benign_flagged'])}/{s['benign_scenarios']}) |",
        f"| Unexpected HIGH/CRITICAL findings in seeded scenarios | {s['unexpected_high_in_seeded']} |",
        f"| Median scenario wall time | {perf['median_wall_seconds']} s |",
        f"| Max worker peak RSS | {perf['max_peak_rss_mb']} MiB |", "",
    ]
    if s["failed"]:
        lines += ["**Failed:** " + ", ".join(f"`{n}`" for n in s["failed"]), ""]
    lines += ["## By category", "", "| Category | Scenarios | Passed |", "|---|---|---|"]
    lines += [f"| {c} | {v['scenarios']} | {v['passed']} |" for c, v in s["by_category"].items()]
    lines += ["", "## Recall by rule", "", "| Rule | Scenarios | Found | Recall |", "|---|---|---|---|"]
    lines += [f"| `{code}` | {v['scenarios']} | {v['found']} | {_pct(v['recall'])} |"
              for code, v in s["recall_by_rule"].items()]
    lines += ["", "## Scenarios", "",
              "| Scenario | Category | Expected | Result | HIGH/CRITICAL found | Wall s | Peak RSS MiB | Samples/s |",
              "|---|---|---|---|---|---|---|---|"]
    for r in card["scenarios"]:
        p = perf["scenarios"].get(r["name"], {})
        high = [c for c, sev in r["found"].items() if sev in HIGH] + ([f"error:{r['error']}"] if r["error"] else [])
        verdict = "pass" if r["passed"] else "FAIL" + (f" (missed {', '.join(r['missed'])})" if r["missed"] else "") + (
            f" (unexpected {', '.join(r['unexpected'])})" if r["unexpected"] else "")
        lines.append(f"| `{r['name']}` | {r['category']} | {', '.join(r['expected']) or '(clean)'} | {verdict} | "
                     f"{', '.join(high) or '-'} | {p.get('wall_seconds', '-')} | {p.get('peak_rss_mb') or '-'} | "
                     f"{p.get('samples_per_second') or '-'} |")
    lines += ["", f"Timings: {perf['jobs']} parallel job(s), Python {perf['python']}, {perf['platform']}, "
                  f"{perf['cpu_count']} CPUs. Timings and memory vary by machine; everything else is reproducible "
                  "for a given seed.", ""]
    return "\n".join(lines)
