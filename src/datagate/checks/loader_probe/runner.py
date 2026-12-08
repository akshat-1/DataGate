"""Probe runner. `python -m datagate.checks.loader_probe.runner` imports the user's loader factory in a
separate process (crash/hang isolation), iterates a few batches per loader and prints JSON statistics.

THIS EXECUTES USER CODE: it is only ever started by an explicit `datagate probe` / `audit --probe`.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import sysconfig
import time
import traceback
from collections.abc import Iterable
from typing import Any

from datagate.checks.code_static.roles import Role, role_of_name
from datagate.checks.loader_probe.batch import split_batch
from datagate.checks.loader_probe.stats import ArrayStats, batch_hash

RESULT_MARKER = "DATAGATE_PROBE_RESULT:"
_STDLIB = sysconfig.get_paths()["stdlib"]
POSITIONAL = ("train", "val", "test")


def name_loaders(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    if isinstance(obj, (tuple, list)) and obj and all(_iterable(v) for v in obj):
        names = POSITIONAL if len(obj) <= 3 else tuple(f"loader{i}" for i in range(len(obj)))
        return {names[i]: v for i, v in enumerate(obj)}
    if _iterable(obj):
        return {"train": obj}
    raise TypeError(f"expected a loader, a tuple of loaders or a dict of loaders, got {type(obj).__name__}")


def _iterable(v: Any) -> bool:
    return isinstance(v, Iterable) and not isinstance(v, (str, bytes, dict))


def loader_role(name: str, index: int) -> str:
    r = role_of_name(name)
    if r is not None:
        return r.value
    return Role.TRAIN.value if index == 0 else Role.EVAL.value


def _error(exc: BaseException) -> dict[str, Any]:
    frames = traceback.extract_tb(exc.__traceback__)
    user = [f for f in frames if "site-packages" not in f.filename and "/datagate/" not in f.filename
            and not f.filename.startswith(("<", _STDLIB))]
    where = (user or frames)[-1] if frames else None
    return {"type": type(exc).__name__, "message": str(exc)[:500],
            "where": f"{os.path.basename(where.filename)}:{where.lineno}" if user and where else None}


def probe_one(loader: Any, batches: int, det_batches: int, check_determinism: bool) -> dict[str, Any]:
    inp, lab = ArrayStats(), ArrayStats()
    hashes: list[str] = []
    out: dict[str, Any] = {"batches": 0, "samples": 0, "error": None, "layout": None, "seconds": 0.0}
    t0 = time.perf_counter()
    try:
        for i, batch in enumerate(loader):
            if i >= batches:
                break
            x, y, layout = split_batch(batch)
            out["layout"] = out["layout"] or layout
            out["batches"] += 1
            if x is not None:
                inp.update(x)
                out["samples"] += int(x.shape[0]) if x.ndim else 1
            if y is not None:
                lab.update(y, labels=True)
            if i < det_batches:
                hashes.append(batch_hash(x, y))
    except Exception as exc:  # user code may raise anything
        out["error"] = _error(exc)
    out["seconds"] = round(time.perf_counter() - t0, 3)
    out["input"] = inp.summary()
    out["label"] = lab.summary()
    out["hashes"] = hashes
    if check_determinism and out["error"] is None and hashes:
        second: list[str] = []
        try:
            for i, batch in enumerate(loader):
                if i >= len(hashes):
                    break
                x, y, _ = split_batch(batch)
                second.append(batch_hash(x, y))
        except Exception as exc:
            out["error"] = _error(exc)
        out["hashes2"] = second
    return out


def collect(loaders: dict[str, Any], batches: int = 10, det_batches: int = 3) -> dict[str, Any]:
    result: dict[str, Any] = {"loaders": []}
    for idx, (name, loader) in enumerate(loaders.items()):
        role = loader_role(name, idx)
        stats = probe_one(loader, batches, det_batches, check_determinism=role == Role.EVAL.value)
        stats.update({"name": name, "role": role})
        result["loaders"].append(stats)
    return result


def run(config: dict[str, Any]) -> dict[str, Any]:
    for p in reversed(config.get("pythonpath") or []):
        if p not in sys.path:
            sys.path.insert(0, p)
    target = config["target"]
    module_name, _, attr = target.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in (attr or "get_loaders").split("."):
            obj = getattr(obj, part)
        made = obj(**(config.get("kwargs") or {})) if callable(obj) else obj
        loaders = name_loaders(made)
    except Exception as exc:
        return {"setup_error": _error(exc), "loaders": []}
    return collect(loaders, int(config.get("batches", 10)), int(config.get("det_batches", 3)))


def main() -> None:
    config = json.loads(sys.stdin.read() or "{}")
    result = run(config)
    sys.stdout.flush()
    print(RESULT_MARKER + json.dumps(result, default=str), flush=True)
    os._exit(0)  # skip interpreter teardown: worker processes / CUDA contexts can hang on exit


if __name__ == "__main__":
    main()
