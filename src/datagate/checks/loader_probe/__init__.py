"""Live DataLoader probe: runs the user's loader factory in a subprocess and checks real batches."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datagate._launch import module_command
from datagate.checks.loader_probe.rules import probe_findings
from datagate.checks.loader_probe.runner import RESULT_MARKER, collect, name_loaders
from datagate.core.findings import make_finding
from datagate.core.models import Finding, Scope
from datagate.core.scrub import scrub_text


@dataclass
class ProbeResult:
    target: str
    findings: list[Finding] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


def run_probe(target: str, *, batches: int = 10, pythonpath: list[str] | None = None,
              kwargs: dict[str, Any] | None = None, timeout: float = 120.0, allow_gpu: bool = False,
              extra_norms: list[tuple[str, list[float], list[float]]] | None = None) -> ProbeResult:
    """Import `module:function` in a child process, iterate `batches` per loader and return findings."""
    if ":" not in target and "." not in target:
        target = f"{target}:get_loaders"
    paths = [str(Path(p).resolve()) for p in (pythonpath or [])] + [os.getcwd()]
    env = dict(os.environ)
    if not allow_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join([*paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    config = {"target": target, "pythonpath": paths, "kwargs": kwargs or {}, "batches": batches, "det_batches": 3}
    try:
        proc = subprocess.run(module_command("datagate.checks.loader_probe.runner"),
                              input=json.dumps(config), capture_output=True, text=True, timeout=timeout, env=env,
                              check=False)
    except subprocess.TimeoutExpired:
        return ProbeResult(target, [make_finding(
            "PROBE_LOADER_ERROR", f"probing {target} timed out after {timeout:.0f}s (a loader hangs or is very slow)",
            affected_count=1, scope=Scope(splits=("<probe>",), column="probe"),
            details={"timeout_seconds": timeout},
            fix="Check for deadlocks in workers (e.g. num_workers with unpicklable objects) or raise --timeout.")])
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(RESULT_MARKER)), None)
    if line is None:
        tail = scrub_text("\n".join(proc.stderr.strip().splitlines()[-6:]))[:800]
        return ProbeResult(target, [make_finding(
            "PROBE_LOADER_ERROR", f"the probe process for {target} crashed (exit code {proc.returncode})",
            affected_count=1, scope=Scope(splits=("<probe>",), column="probe"),
            details={"exit_code": proc.returncode, "stderr_tail": tail})])
    raw = json.loads(line[len(RESULT_MARKER):])
    _scrub(raw)
    return ProbeResult(target, probe_findings(raw, extra_norms), raw)


def _scrub(raw: dict[str, Any]) -> None:
    for item in [raw.get("setup_error"), *(ld.get("error") for ld in raw.get("loaders", []))]:
        if item and item.get("message"):
            item["message"] = scrub_text(item["message"])


def probe_loaders(train: Any = None, val: Any = None, test: Any = None, *, batches: int = 10,
                  loaders: dict[str, Any] | None = None) -> Any:
    """In-process probe for notebooks: `datagate.probe_loaders(train_dl, val_dl)` -> AuditReport."""
    from datagate.core.engine import code_only_report

    if loaders is None:
        loaders = {k: v for k, v in (("train", train), ("val", val), ("test", test)) if v is not None}
    raw = collect(name_loaders(loaders), batches=batches)
    _scrub(raw)
    return code_only_report("<in-process loaders>", probe_findings(raw))
