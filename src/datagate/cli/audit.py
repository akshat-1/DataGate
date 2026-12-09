"""`datagate audit`: audit a local dataset or remote dataset link."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.markup import escape

from datagate.cli.main import app
from datagate.cli.output import plan_outputs, show, write_label_suspects, write_outputs
from datagate.config.loader import resolve_config
from datagate.core.engine import ProbeSpec, ScanHooks, run_audit
from datagate.core.errors import UsageError
from datagate.reporting.evidence_store import EvidenceSpool


def _csv_list(values: Optional[list[str]]) -> list[str]:  # noqa: UP045
    out: list[str] = []
    for v in values or []:
        out.extend(p.strip() for p in v.split(",") if p.strip())
    return out


def make_probe_spec(probe: str | None, pythonpath: list[str] | None, kwargs_json: str | None, batches: int | None,
                    timeout: float, allow_gpu: bool, default_batches: int = 10) -> ProbeSpec | None:
    if not probe:
        if kwargs_json:
            raise UsageError("--probe-kwargs needs --probe")
        return None
    try:
        kwargs = json.loads(kwargs_json) if kwargs_json else {}
    except ValueError as exc:
        raise UsageError(f"--probe-kwargs is not valid JSON: {exc}") from exc
    if not isinstance(kwargs, dict):
        raise UsageError("--probe-kwargs must be a JSON object")
    batches = default_batches if batches is None else batches
    if batches < 1:
        raise UsageError("--probe-batches must be >= 1")
    return ProbeSpec(target=probe, batches=batches, pythonpath=list(pythonpath or []), kwargs=kwargs,
                     timeout=timeout, allow_gpu=allow_gpu)


@app.command()
def audit(
    target: str = typer.Argument(..., help="Local path, or a dataset URL (hf://, huggingface.co, http(s)://...)."),
    splits: Optional[str] = typer.Option(None, "--splits", help="Comma-separated splits to audit, e.g. train,val,test."),  # noqa: UP045
    preset: Optional[str] = typer.Option(None, "--preset", help="quick | standard | strict."),  # noqa: UP045
    config: Optional[str] = typer.Option(None, "--config", help="Path to a .datagate.yaml (default: ./.datagate.yaml)."),  # noqa: UP045
    out: Optional[list[str]] = typer.Option(None, "--out", help="Write a report; format from extension (.html/.json/.sarif). Repeatable."),  # noqa: UP045
    fmt: Optional[list[str]] = typer.Option(None, "--format", help="terminal | json | sarif | html. Repeatable."),  # noqa: UP045
    remote_mode: Optional[str] = typer.Option(None, "--remote-mode", help="bounded | full-stream | inspect-only."),  # noqa: UP045
    inspect_only: bool = typer.Option(False, "--inspect-only", help="Show the remote manifest and scan plan; read no samples."),
    full_stream: bool = typer.Option(False, "--full-stream", help="Lift sample/byte caps (archive and row guards stay on)."),
    max_samples: Optional[int] = typer.Option(None, "--max-samples", help="Sample cap (remote default 20000; local: unlimited)."),  # noqa: UP045
    max_download_mb: Optional[float] = typer.Option(None, "--max-download-mb", help="Remote byte cap in MB (default 500)."),  # noqa: UP045
    remote_files: Optional[list[str]] = typer.Option(None, "--remote-files", help="Glob(s) selecting remote files, e.g. '*.parquet'."),  # noqa: UP045
    anon: bool = typer.Option(False, "--anon", help="Cloud buckets (s3/gs/az): read public data without credentials."),
    cache_dir: Optional[str] = typer.Option(None, "--cache-dir", help="Fingerprint cache: reuse results for unchanged sources and flag upstream drift (also DATAGATE_CACHE_DIR)."),  # noqa: UP045
    no_cache: bool = typer.Option(False, "--no-cache", help="Ignore the fingerprint cache for this run."),
    manifest: Optional[str] = typer.Option(None, "--manifest", help="Apply a `datagate fix` splits_manifest.csv virtually (files untouched)."),  # noqa: UP045
    exclude: Optional[str] = typer.Option(None, "--exclude", help="Skip the sample ids in a `datagate fix` exclude_ids.json."),  # noqa: UP045
    label_column: Optional[str] = typer.Option(None, "--label-column"),  # noqa: UP045
    text_column: Optional[str] = typer.Option(None, "--text-column"),  # noqa: UP045
    image_column: Optional[str] = typer.Option(None, "--image-column"),  # noqa: UP045
    split_column: Optional[str] = typer.Option(None, "--split-column"),  # noqa: UP045
    id_column: Optional[str] = typer.Option(None, "--id-column"),  # noqa: UP045
    group_column: Optional[str] = typer.Option(None, "--group-column"),  # noqa: UP045
    time_column: Optional[str] = typer.Option(None, "--time-column"),  # noqa: UP045
    fail_on: Optional[str] = typer.Option(None, "--fail-on", help="INFO | WARN | HIGH | CRITICAL."),  # noqa: UP045
    seed: Optional[int] = typer.Option(None, "--seed"),  # noqa: UP045
    workers: Optional[int] = typer.Option(None, "--workers", help="Threads for image decoding."),  # noqa: UP045
    code: Optional[list[str]] = typer.Option(None, "--code", help="Lint training code under this path (repeatable)."),  # noqa: UP045
    probe: Optional[str] = typer.Option(None, "--probe", help="module:function returning DataLoaders. RUNS YOUR CODE."),  # noqa: UP045
    pythonpath: Optional[list[str]] = typer.Option(None, "--pythonpath", help="Extra import path for --probe (repeatable)."),  # noqa: UP045
    probe_kwargs: Optional[str] = typer.Option(None, "--probe-kwargs", help="JSON keyword arguments for the probe function."),  # noqa: UP045
    probe_batches: Optional[int] = typer.Option(None, "--probe-batches", help="Batches per loader (default: preset)."),  # noqa: UP045
    probe_timeout: float = typer.Option(120.0, "--probe-timeout", help="Seconds before the probe is stopped."),
    allow_gpu: bool = typer.Option(False, "--allow-gpu", help="Let the probe see GPUs (default: CPU only)."),
    target_column: Optional[list[str]] = typer.Option(None, "--target-column", help="Target column(s) for code checks."),  # noqa: UP045
    semantic: bool = typer.Option(False, "--semantic", help="Embedding checks: semantic leaks, outliers, shift (needs datagate[semantic])."),
    encoder: Optional[str] = typer.Option(None, "--encoder", help="fastembed (default; downloads a model once) or hashing (no model)."),  # noqa: UP045
    embeddings: Optional[str] = typer.Option(None, "--embeddings", help="Precomputed embeddings (.parquet sample_id+embedding, or .npz)."),  # noqa: UP045
    label_noise: bool = typer.Option(False, "--label-noise", help="Rank likely label errors (writes label_suspects.csv next to --out)."),
    semantic_max_samples: Optional[int] = typer.Option(None, "--semantic-max-samples", help="Embedding sample cap per split."),  # noqa: UP045
    save_evidence: Optional[str] = typer.Option(None, "--save-evidence", help="Write previews of evidence samples (thumbnails, text/row snippets) to this folder for `datagate view`; works for remote datasets without re-downloading."),  # noqa: UP045
    evidence_max_mb: float = typer.Option(256.0, "--evidence-max-mb", help="Disk cap for the preview spool used by --save-evidence."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show every finding with evidence."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No terminal report (files are still written)."),
) -> int:
    """Audit a dataset (local path or remote link), optionally with its training code and DataLoaders."""
    if inspect_only and full_stream:
        raise UsageError("--inspect-only and --full-stream are mutually exclusive")
    mode = remote_mode
    if inspect_only:
        mode = "inspect-only"
    elif full_stream:
        mode = "full-stream"
    overrides: dict[str, Any] = {
        "preset": preset, "fail_on": fail_on, "seed": seed, "workers": workers,
        "dataset": {"label_column": label_column, "text_column": text_column, "image_column": image_column,
                    "split_column": split_column, "id_column": id_column, "group_column": group_column,
                    "timestamp_column": time_column, "split_manifest": manifest, "exclude_ids": exclude},
        "remote": {"mode": mode, "max_samples": max_samples, "max_download_mb": max_download_mb,
                   "files": _csv_list(remote_files) or None, "anon": True if anon else None},
        "code": {"target_columns": _csv_list(target_column) or None},
        # previews are captured while streaming, so a fingerprint-cache hit (which skips the stream) is disabled
        "cache": {"dir": cache_dir, "enabled": False if (no_cache or save_evidence) else None},
        "semantic": {"enabled": True if semantic or encoder or embeddings or semantic_max_samples else None,
                     "encoder": encoder, "embeddings": embeddings, "label_noise": True if label_noise else None,
                     "max_train": semantic_max_samples, "max_eval": semantic_max_samples},
    }
    cfg = resolve_config(config, overrides)
    formats = _csv_list(fmt) or list(cfg.raw.report.formats)
    planned = plan_outputs(list(out or []), formats)
    probe_spec = make_probe_spec(probe, pythonpath, probe_kwargs, probe_batches, probe_timeout, allow_gpu,
                                 int(cfg.threshold("probe_batches")))
    if evidence_max_mb <= 0:
        raise UsageError("--evidence-max-mb must be positive")
    spool = EvidenceSpool(save_evidence, max_mb=evidence_max_mb) if save_evidence else None
    try:
        report = run_audit(target, cfg, split_filter=_csv_list([splits]) if splits else None,
                           code_paths=_csv_list(code) or None, probe=probe_spec,
                           hooks=ScanHooks(extra=[spool]) if spool else None)
    except BaseException:
        if spool is not None:
            spool.discard()
        raise
    console = Console()
    if spool is not None:
        index = spool.export(report)
        if not quiet:
            note = " (spool cap reached: some samples have no preview)" if index["spool_full"] else ""
            console.print(f"[dim]wrote {len(index['samples'])} evidence previews → "
                          f"{escape(str(Path(save_evidence or '') / 'index.json'))}{note}[/]", highlight=False)
    if not quiet:
        show(report, console, verbose)
    write_outputs(report, planned, None if quiet else console)
    write_label_suspects(report, planned, None if quiet else console)
    return report.exit_code
