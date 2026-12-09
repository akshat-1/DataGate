"""Parent side of `probe --profile`: start the instrumented subprocess and analyse its summary."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datagate._launch import module_command
from datagate.checks.loader_probe.runner import RESULT_MARKER
from datagate.core.findings import make_finding
from datagate.core.models import Finding, Scope
from datagate.core.scrub import scrub_text
from datagate.profiler.analyze import profile_findings


@dataclass
class ProfileResult:
    target: str
    findings: list[Finding] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


def run_profile(target: str, *, batches: int = 30, pythonpath: list[str] | None = None,
                kwargs: dict[str, Any] | None = None, timeout: float = 300.0, allow_gpu: bool = False,
                step_ms: float = 0.0, sweep: list[int] | None = None) -> ProfileResult:
    """Profile every loader returned by `module:function` in a child process (THIS RUNS USER CODE)."""
    if ":" not in target and "." not in target:
        target = f"{target}:get_loaders"
    paths = [str(Path(p).resolve()) for p in (pythonpath or [])] + [os.getcwd()]
    env = dict(os.environ)
    if not allow_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join([*paths, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    config = {"target": target, "pythonpath": paths, "kwargs": kwargs or {}, "batches": batches,
              "step_ms": step_ms, "sweep": list(sweep or []), "allow_gpu": allow_gpu}
    scope = Scope(splits=("<profile>",), column="profile")
    try:
        proc = subprocess.run(module_command("datagate.profiler.instrument"), input=json.dumps(config),
                              capture_output=True, text=True, timeout=timeout, env=env, check=False)
    except subprocess.TimeoutExpired:
        return ProfileResult(target, [make_finding(
            "PROBE_LOADER_ERROR", f"profiling {target} timed out after {timeout:.0f}s", affected_count=1,
            scope=scope, details={"timeout_seconds": timeout},
            fix="Profile fewer batches (--profile-batches), fewer --sweep-workers settings, or raise --timeout.")])
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith(RESULT_MARKER)), None)
    if line is None:
        tail = scrub_text("\n".join(proc.stderr.strip().splitlines()[-6:]))[:800]
        return ProfileResult(target, [make_finding(
            "PROBE_LOADER_ERROR", f"the profiler process for {target} crashed (exit code {proc.returncode})",
            affected_count=1, scope=scope, details={"exit_code": proc.returncode, "stderr_tail": tail})])
    raw = json.loads(line[len(RESULT_MARKER):])
    if raw.get("setup_error"):
        return ProfileResult(target, [], raw)  # the probe pass already reports setup errors
    return ProfileResult(target, profile_findings(raw, allow_gpu), raw)
