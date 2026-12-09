"""Profiler runner: `python -m datagate.profiler.instrument` (reads a JSON config on stdin).

THIS EXECUTES USER CODE. It imports the loader factory exactly like the probe runner, then rebuilds every
torch DataLoader around a `ProfiledDataset` (a DataLoader's dataset cannot be swapped after construction)
with the same sampler / batch_sampler / collate_fn / worker settings, and times:

* per sample: wall and CPU time of `__getitem__`, and the share spent inside `dataset.transform`;
* per batch: collate time (inside the worker) and the main-process stall (`next()` latency);
* per worker: RSS over time (psutil, /proc, or nothing).

Workers append records to one JSON-lines file per process in a private temp dir (works for fork and spawn
start methods), which is summarised after the workers have exited. The output is a compact summary; the
parent (`profiler.analyze`) turns it into findings. Non-torch iterables are timed per batch only.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from typing import Any

from datagate.checks.loader_probe.batch import split_batch
from datagate.checks.loader_probe.runner import RESULT_MARKER, _error, loader_role, name_loaders
from datagate.profiler.memory import current_rss_bytes

RSS_EVERY = 8          # record worker RSS every N samples
MAX_SERIES = 400       # cap on per-batch latencies kept in the summary
MAX_RSS_POINTS = 60

_TF = [0.0]            # accumulated transform wall time in this process


class _Sink:
    """Per-process JSON-lines writer; picklable (only the directory travels to workers)."""

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self._pid = -1
        self._fh: Any = None
        self._n = 0

    def __getstate__(self) -> dict[str, Any]:
        return {"directory": self.directory}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["directory"])  # type: ignore[misc]

    def write(self, rec: dict[str, Any]) -> None:
        pid = os.getpid()
        if pid != self._pid:  # first write in this process (or after fork)
            self._pid, self._n = pid, 0
            self._fh = open(os.path.join(self.directory, f"{pid}.jsonl"), "a", buffering=1,  # noqa: SIM115
                            encoding="utf-8")
        if rec.get("k") == "s":
            self._n += 1
            if self._n == 1 or self._n % RSS_EVERY == 0:
                rec["rss"] = current_rss_bytes()
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _worker_id() -> int:
    try:
        from torch.utils.data import get_worker_info

        info = get_worker_info()
        return int(info.id) if info is not None else -1
    except Exception:
        return -1


class TimedTransform:
    """Wraps `dataset.transform` to measure how much of `__getitem__` is spent transforming."""

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return self.fn(*args, **kwargs)
        finally:
            _TF[0] += time.perf_counter() - t0


class TimedCollate:
    def __init__(self, fn: Any, sink: _Sink) -> None:
        self.fn, self.sink = fn, sink

    def __call__(self, batch: Any) -> Any:
        t0 = time.perf_counter()
        out = self.fn(batch)
        self.sink.write({"k": "c", "w": _worker_id(), "t": time.perf_counter() - t0})
        return out


def _timed_fetch(fetch: Any, sink: _Sink) -> Any:
    tf0, w0, c0 = _TF[0], time.perf_counter(), time.process_time()
    item = fetch()
    sink.write({"k": "s", "w": _worker_id(), "t": time.perf_counter() - w0, "cpu": time.process_time() - c0,
                "tf": _TF[0] - tf0})
    return item


class ProfiledDataset:
    """Map-style wrapper: same items, plus one timing record per `__getitem__`."""

    def __init__(self, dataset: Any, sink: _Sink) -> None:
        self.dataset, self.sink = dataset, sink

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: Any) -> Any:
        return _timed_fetch(lambda: self.dataset[idx], self.sink)


try:  # IterableDataset must be a real subclass for DataLoader to treat it as iterable
    from torch.utils.data import IterableDataset as _TorchIterable

    class ProfiledIterable(_TorchIterable):  # type: ignore[misc,type-arg,unused-ignore]
        def __init__(self, dataset: Any, sink: _Sink) -> None:
            self.dataset, self.sink = dataset, sink

        def __iter__(self) -> Any:
            it = iter(self.dataset)
            while True:
                try:
                    yield _timed_fetch(lambda: next(it), self.sink)
                except StopIteration:
                    return
except Exception:  # torch not installed: only plain iterables can be profiled
    ProfiledIterable = None  # type: ignore[assignment,misc]


def wrap_transforms(dataset: Any) -> bool:
    """Wrap `transform` (or `transforms`) on the dataset or the datasets it wraps (Subset etc.)."""
    node, found = dataset, False
    for _ in range(4):
        if node is None:
            break
        for attr in ("transform", "transforms"):
            fn = getattr(node, attr, None)
            if callable(fn) and not isinstance(fn, TimedTransform):
                try:
                    setattr(node, attr, TimedTransform(fn))
                    found = True
                    break
                except Exception:
                    continue
        node = getattr(node, "dataset", None)
    return found


def _is_torch_loader(obj: Any) -> bool:
    if "torch" not in sys.modules:
        return False
    from torch.utils.data import DataLoader

    return isinstance(obj, DataLoader)


def loader_config(dl: Any) -> dict[str, Any]:
    if not _is_torch_loader(dl):
        return {"torch": False}
    from torch.utils.data import IterableDataset

    try:
        n = len(dl.dataset)
    except Exception:
        n = None
    return {"torch": True, "num_workers": dl.num_workers, "batch_size": dl.batch_size,
            "persistent_workers": bool(dl.persistent_workers), "pin_memory": bool(dl.pin_memory),
            "prefetch_factor": dl.prefetch_factor, "iterable": isinstance(dl.dataset, IterableDataset),
            "dataset_len": n, "worker_init_fn": dl.worker_init_fn is not None}


def rebuild(dl: Any, sink: _Sink | None, num_workers: int | None = None, allow_gpu: bool = False) -> Any:
    """A new DataLoader equivalent to `dl`, optionally instrumented and with another worker count."""
    from torch.utils.data import DataLoader, IterableDataset

    nw = dl.num_workers if num_workers is None else num_workers
    ds = dl.dataset
    collate = dl.collate_fn
    if sink is not None:
        wrap_transforms(ds)
        iterable = isinstance(ds, IterableDataset)
        ds = ProfiledIterable(ds, sink) if iterable else ProfiledDataset(ds, sink)
        collate = TimedCollate(collate, sink)
    kw: dict[str, Any] = {"num_workers": nw, "collate_fn": collate, "timeout": dl.timeout if nw else 0,
                          "worker_init_fn": dl.worker_init_fn, "generator": dl.generator,
                          "pin_memory": bool(dl.pin_memory and allow_gpu)}
    if nw:
        kw["multiprocessing_context"] = dl.multiprocessing_context
        kw["prefetch_factor"] = dl.prefetch_factor or 2
        kw["persistent_workers"] = bool(dl.persistent_workers)
    if hasattr(dl, "in_order"):
        kw["in_order"] = dl.in_order
    if isinstance(dl.dataset, IterableDataset):
        kw.update(batch_size=dl.batch_size, drop_last=dl.drop_last)
    elif dl.batch_sampler is not None:
        kw["batch_sampler"] = dl.batch_sampler
    else:
        kw.update(batch_size=None, sampler=dl.sampler)
    return DataLoader(ds, **kw)


def _batch_size(batch: Any) -> int:
    try:
        x: Any = split_batch(batch)[0]
        return int(x.shape[0]) if x is not None and x.ndim else 1
    except Exception:
        return 1


def time_batches(loader: Any, batches: int, step_ms: float) -> dict[str, Any]:
    """Iterate like a training loop; `next()` latency is the time the training step would stall."""
    lat: list[float] = []
    samples = 0
    error = None
    t0 = time.perf_counter()
    it = None
    try:
        it = iter(loader)
        for _ in range(batches):
            b0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            lat.append(time.perf_counter() - b0)
            samples += _batch_size(batch)
            del batch
            if step_ms > 0:
                time.sleep(step_ms / 1000.0)
    except Exception as exc:  # user code may raise anything
        error = _error(exc)
    total = time.perf_counter() - t0
    del it  # shuts non-persistent workers down before the record files are read
    return {"latencies": lat, "samples": samples, "seconds": total, "error": error}


def _downsample(points: list[tuple[int, int]], k: int = MAX_RSS_POINTS) -> list[tuple[int, int]]:
    if len(points) <= k:
        return points
    step = len(points) / k
    return [points[min(len(points) - 1, int(i * step))] for i in range(k)] + [points[-1]]


def read_records(directory: str) -> dict[str, Any]:
    samples = {"n": 0, "wall": 0.0, "cpu": 0.0, "tf": 0.0, "max": 0.0}
    walls: list[float] = []
    collate = {"n": 0, "wall": 0.0}
    rss: dict[str, list[tuple[int, int]]] = {}
    for name in sorted(os.listdir(directory)):
        counts: dict[int, int] = {}
        with open(os.path.join(directory, name), encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a worker killed mid-write
                wid = int(rec.get("w", -1))
                if rec.get("k") == "c":
                    collate["n"] += 1
                    collate["wall"] += rec["t"]
                    continue
                counts[wid] = counts.get(wid, 0) + 1
                samples["n"] += 1
                samples["wall"] += rec["t"]
                samples["cpu"] += rec["cpu"]
                samples["tf"] += rec["tf"]
                samples["max"] = max(samples["max"], rec["t"])
                walls.append(rec["t"])
                if rec.get("rss"):
                    key = "main" if wid < 0 else f"worker{wid}"
                    rss.setdefault(key, []).append((counts[wid], int(rec["rss"])))
    walls.sort()
    samples["median"] = walls[len(walls) // 2] if walls else 0.0
    return {"sample": samples, "collate": collate, "rss": {k: _downsample(v) for k, v in rss.items()}}


def profile_loader(loader: Any, batches: int, step_ms: float, allow_gpu: bool,
                   sweep: list[int] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"config": loader_config(loader)}
    if not out["config"]["torch"]:
        timing = time_batches(loader, batches, step_ms)
    else:
        rec_dir = tempfile.mkdtemp(prefix=f"datagate-{os.getpid()}-prof-")
        try:
            try:
                dl = rebuild(loader, _Sink(rec_dir), allow_gpu=allow_gpu)
            except Exception as exc:
                out["config"]["rebuild_error"] = _error(exc)["message"]
                dl = loader  # fall back to batch-level timing of the original loader
            timing = time_batches(dl, batches, step_ms)
            del dl
            out.update(read_records(rec_dir))
        finally:
            shutil.rmtree(rec_dir, ignore_errors=True)
        if sweep:
            out["sweep"] = sweep_workers(loader, batches, sweep, allow_gpu)
    lat = timing.pop("latencies")
    out.update(timing)
    out["batches"] = len(lat)
    out["first_batch_s"] = lat[0] if lat else None
    out["latencies"] = [round(v, 6) for v in lat[:MAX_SERIES]]
    out["step_ms"] = step_ms
    return out


def sweep_workers(loader: Any, batches: int, settings: list[int], allow_gpu: bool) -> list[dict[str, Any]]:
    res = []
    for k in settings:
        try:
            timing = time_batches(rebuild(loader, None, num_workers=k, allow_gpu=allow_gpu), batches, 0.0)
        except Exception as exc:
            res.append({"num_workers": k, "error": _error(exc)["message"]})
            continue
        lat = timing["latencies"]
        steady = sum(lat[1:])
        n_steady = max(0, timing["samples"] - (timing["samples"] / max(1, len(lat))))
        res.append({"num_workers": k, "batches": len(lat), "first_batch_s": round(lat[0], 6) if lat else None,
                    "samples_per_s": round(n_steady / steady, 3) if steady > 0 else None,
                    "error": timing["error"]["message"] if timing["error"] else None})
    return res


def run(config: dict[str, Any]) -> dict[str, Any]:
    for p in reversed(config.get("pythonpath") or []):
        if p not in sys.path:
            sys.path.insert(0, p)
    import importlib

    module_name, _, attr = config["target"].partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in (attr or "get_loaders").split("."):
            obj = getattr(obj, part)
        made = obj(**(config.get("kwargs") or {})) if callable(obj) else obj
        loaders = name_loaders(made)
    except Exception as exc:
        return {"setup_error": _error(exc), "loaders": []}
    batches = int(config.get("batches", 30))
    step_ms = float(config.get("step_ms") or 0.0)
    allow_gpu = bool(config.get("allow_gpu"))
    sweep = [int(k) for k in config.get("sweep") or []]
    names = list(loaders)
    roles = {n: loader_role(n, i) for i, n in enumerate(names)}
    sweep_for = next((n for n in names if roles[n] == "train"), names[0] if names else None)
    result: dict[str, Any] = {"loaders": [], "cpu_count": os.cpu_count() or 1, "cuda_available": _cuda()}
    for name in names:
        prof = profile_loader(loaders[name], batches, step_ms, allow_gpu, sweep if name == sweep_for else None)
        prof.update({"name": name, "role": roles[name]})
        result["loaders"].append(prof)
    return result


def _cuda() -> bool:
    if "torch" not in sys.modules:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main() -> None:
    config = json.loads(sys.stdin.read() or "{}")
    result = run(config)
    sys.stdout.flush()
    print(RESULT_MARKER + json.dumps(result, default=str), flush=True)
    os._exit(0)  # worker processes / CUDA contexts can hang interpreter teardown


if __name__ == "__main__":
    main()
