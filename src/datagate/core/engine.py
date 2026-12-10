"""AuditEngine: resolve -> open source -> one streaming pass -> detectors -> AuditReport."""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from datagate import __version__
from datagate.checks.base import AuditContext, Detector
from datagate.checks.distribution.labels import LabelDistributionDetector
from datagate.checks.distribution.remote_skew import RemoteSkewDetector
from datagate.checks.distribution.shortcuts import ShortcutDetector
from datagate.checks.integrity.files import FilesDetector
from datagate.checks.integrity.images import ImageDetector
from datagate.checks.integrity.schema import SchemaDetector
from datagate.checks.integrity.tabular import TabularDetector
from datagate.checks.integrity.text import TextDetector
from datagate.checks.leakage.exact import ExactDuplicateDetector
from datagate.checks.leakage.group import GroupLeakageDetector
from datagate.checks.leakage.near import ImageNearDuplicateDetector, TextNearDuplicateDetector
from datagate.checks.leakage.store import FingerprintStore
from datagate.checks.leakage.temporal import TemporalDetector
from datagate.config.loader import ResolvedConfig
from datagate.connectors.factory import open_source
from datagate.connectors.layout import order_splits
from datagate.connectors.remote.budget import MB, Budget, Staging
from datagate.connectors.remote.http_client import HttpClient, RetryPolicy
from datagate.connectors.remote.resolver import SourceSpec, resolve
from datagate.core.errors import EXIT_FINDINGS, EXIT_OK, BudgetExhausted, RemoteAccessError
from datagate.core.features import FeatureExtractor
from datagate.core.findings import make_finding, sort_findings
from datagate.core.models import (
    AccessMode,
    AuditReport,
    ConfidenceBasis,
    CoverageBadge,
    DatasetManifest,
    DatasetSummary,
    Finding,
    RemoteMeta,
    ScanPlan,
    Scope,
    Severity,
    SplitSummary,
)
from datagate.core.records import EventSink, SampleChunk
from datagate.core.scrub import scrub_text
from datagate.remediation.fingerprint_cache import (
    FingerprintCache,
    collect_validators,
    config_fingerprint,
    drift_finding,
    resolve_cache_dir,
)
from datagate.remediation.overrides import SplitOverrides

log = logging.getLogger("datagate.engine")


@dataclass
class ProbeSpec:
    target: str
    batches: int = 10
    pythonpath: list[str] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)
    timeout: float = 120.0
    allow_gpu: bool = False
MAX_LABELS_TRACKED = 1000
MAX_COLUMNS_TRACKED = 500


def build_detectors(cfg: ResolvedConfig, *, local: bool = True) -> list[Detector]:
    dets: list[Detector] = []
    if cfg.enabled("integrity"):
        dets += [
            FilesDetector(),
            ImageDetector(cfg.threshold("extreme_aspect_ratio"), int(cfg.threshold("tiny_image_px"))),
            TextDetector(),
            TabularDetector(cfg.threshold("missing_label_high_ratio")),
        ]
    if cfg.enabled("schema"):
        dets.append(SchemaDetector())
    thumbs = cfg.raw.report.embed_thumbnails
    hot = int(cfg.threshold("hot_bucket_limit"))
    if cfg.enabled("exact_dups") or cfg.enabled("near_dups"):
        store = FingerprintStore(float_decimals=int(cfg.threshold("float_decimals")), keep_refs=local and thumbs)
        store.short_chars = int(cfg.threshold("short_text_chars"))
        store.short_tokens = int(cfg.threshold("short_text_tokens"))
        dets.append(store)
        if cfg.enabled("exact_dups"):
            dets.append(ExactDuplicateDetector(store, thumbnails=thumbs))
        if cfg.enabled("near_dups"):
            dets.append(ImageNearDuplicateDetector(store, int(cfg.threshold("near_dup_image_hamming")), hot, thumbs))
            dets.append(TextNearDuplicateDetector(store, cfg.threshold("near_dup_text_jaccard"), hot))
    if cfg.enabled("temporal_group"):
        ds = cfg.raw.dataset
        dets.append(TemporalDetector(high_ratio=cfg.threshold("temporal_high_ratio"),
                                     min_parse_ratio=cfg.threshold("temporal_min_parse_ratio"),
                                     window_start=ds.window_start_column, window_end=ds.window_end_column,
                                     explicit_timestamp=ds.timestamp_column is not None))
        dets.append(GroupLeakageDetector(critical_ratio=cfg.threshold("group_critical_ratio"),
                                         group_pattern=ds.group_pattern, explicit_column=ds.group_column is not None))
    if cfg.enabled("distribution"):
        dets.append(LabelDistributionDetector(imbalance_ratio=cfg.threshold("imbalance_ratio"),
                                              shift_warn=cfg.threshold("label_shift_warn"),
                                              shift_high=cfg.threshold("label_shift_high"),
                                              min_eval=int(cfg.threshold("min_eval_for_shift"))))
        dets.append(ShortcutDetector(purity=cfg.threshold("shortcut_purity"),
                                     coverage=cfg.threshold("shortcut_coverage"),
                                     min_support=int(cfg.threshold("shortcut_min_support")),
                                     cramers_v_high=cfg.threshold("shortcut_cramers_v_high"),
                                     min_samples=int(cfg.threshold("shortcut_min_samples"))))
        dets.append(RemoteSkewDetector())
    if cfg.enabled("semantic"):
        from datagate.intelligence.detector import SemanticDetector

        store_ref = next((d for d in dets if isinstance(d, FingerprintStore)), None)
        dets.append(SemanticDetector(cfg, store_ref, thumbnails=thumbs))
    return dets


def now_iso() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch and epoch.isdigit():
        return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def make_budget(spec: SourceSpec, cfg: ResolvedConfig) -> Budget:
    rc = cfg.raw.remote
    common = dict(max_member_bytes=int(rc.max_member_mb * MB), max_row_bytes=int(rc.max_row_kb * 1024),
                  max_compression_ratio=rc.max_compression_ratio)
    if spec.provider == "local":
        return Budget(max_bytes=None, max_samples=cfg.explicit_max_samples, **common)  # type: ignore[arg-type]
    return Budget(max_bytes=cfg.max_download_bytes, max_samples=cfg.max_samples, **common)  # type: ignore[arg-type]


class _SplitTracker:
    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.labels: dict[str, Counter[str]] = defaultdict(Counter)
        self.truncated: set[str] = set()
        self.modality: dict[str, str] = {}
        self.columns: dict[str, dict[str, str]] = defaultdict(dict)

    def observe(self, chunk: SampleChunk) -> None:
        self.counts[chunk.split] += len(chunk)
        self.modality.setdefault(chunk.split, chunk.modality.value)
        if chunk.table is not None:
            cols = self.columns[chunk.split]
            for f in chunk.table.schema:
                if f.name not in cols and len(cols) < MAX_COLUMNS_TRACKED:
                    cols[f.name] = str(f.type)
        if chunk.labels is None:
            return
        lab = self.labels[chunk.split]
        for v in chunk.labels:
            key = "<missing>" if v is None else str(v)
            if key in lab or len(lab) < MAX_LABELS_TRACKED:
                lab[key] += 1
            else:
                self.truncated.add(chunk.split)

    def summaries(self) -> list[SplitSummary]:
        return [SplitSummary(name=s, samples=self.counts[s], modality=self.modality.get(s),
                             label_counts=dict(sorted(self.labels[s].items())),
                             label_counts_truncated=s in self.truncated, columns=dict(self.columns.get(s, {})))
                for s in order_splits(list(self.counts))]


@dataclass
class ScanHooks:
    """Extra observers for one scan (used by `datagate fix`); `detectors` holds every detector after finalize."""

    extra: list[Detector] = field(default_factory=list)
    detectors: list[Detector] = field(default_factory=list)
    complete: bool = True


def run_audit(target: str, cfg: ResolvedConfig, *, split_filter: list[str] | None = None,
              inspect_only: bool = False, code_paths: list[str] | None = None,
              probe: ProbeSpec | None = None, hooks: ScanHooks | None = None) -> AuditReport:
    report = _run_data_audit(target, cfg, split_filter=split_filter, inspect_only=inspect_only, hooks=hooks)
    if code_paths or cfg.raw.code.paths or probe is not None:
        report = attach_code_findings(report, cfg, code_paths, probe)
    return report


def _run_data_audit(target: str, cfg: ResolvedConfig, *, split_filter: list[str] | None,
                    inspect_only: bool, hooks: ScanHooks | None = None) -> AuditReport:
    started = time.perf_counter()
    spec = resolve(target)
    budget = make_budget(spec, cfg)
    events = EventSink()
    remote = spec.provider != "local"
    inspect_only = inspect_only or cfg.remote_mode == "inspect-only"
    client = HttpClient(budget, timeout=cfg.raw.remote.timeout_s, retry=RetryPolicy(seed=cfg.raw.seed)) \
        if remote else None
    overrides = SplitOverrides.load(cfg.raw.dataset.split_manifest, cfg.raw.dataset.exclude_ids)
    cache = _open_cache(cfg) if not inspect_only and hooks is None else None
    try:
        with Staging(budget) as staging:
            adapter = open_source(spec, cfg, budget, events, staging, client, split_filter)
            try:
                if inspect_only:
                    return _inspect_report(spec, cfg, adapter, budget, client, started)
                session = None
                if cache is not None:
                    session = _CacheSession(cache, spec, cfg, adapter, split_filter,
                                            overrides.digest if overrides else "")
                    hit = session.reuse(budget, started)
                    if hit is not None:
                        return hit
                return _scan(spec, cfg, adapter, budget, events, started, session, hooks, overrides)
            finally:
                close = getattr(adapter, "close", None)
                if close is not None:
                    close()
    finally:
        if client is not None:
            client.close()
        if cache is not None:
            cache.close()


def _open_cache(cfg: ResolvedConfig) -> FingerprintCache | None:
    if not cfg.raw.cache.enabled:
        return None
    directory = resolve_cache_dir(cfg.raw.cache.dir)
    if directory is None:
        return None
    try:
        return FingerprintCache(directory, max_mb=cfg.raw.cache.max_mb)
    except (OSError, sqlite3.Error) as exc:
        log.warning("fingerprint cache unavailable (%s); continuing without it", exc)
        return None


class _CacheSession:
    """Fingerprint-cache bookkeeping for one audit: reuse, drift findings, save."""

    def __init__(self, cache: FingerprintCache, spec: SourceSpec, cfg: ResolvedConfig, adapter: Any,
                 split_filter: list[str] | None, extra_key: str = "") -> None:
        self.cache = cache
        self.spec = spec
        self.source = spec.display + (f" [splits: {','.join(sorted(split_filter))}]" if split_filter else "")
        self.config = config_fingerprint(cfg.raw.model_dump(mode="json"), split_filter, extra_key)
        self.validators = collect_validators(adapter)

    def reuse(self, budget: Budget, started: float) -> AuditReport | None:
        cached = self.cache.lookup(self.source, self.config, self.validators)
        if cached is None:
            return None
        report = AuditReport.model_validate_json(cached)
        note = (f"results reused from the fingerprint cache: all {len(self.validators.files)} file(s) are unchanged "
                "since the previous audit with this configuration (no samples were read)")
        report.dataset.inferences = [*report.dataset.inferences, note]
        report.generated_at = now_iso()
        report.perf = {"total_seconds": round(time.perf_counter() - started, 3), "cache_hit": 1.0,
                       "bytes_read_now": float(budget.bytes_transferred)}
        return finalize_report(report)

    def findings(self, store: FingerprintStore | None, max_evidence: int) -> list[Finding]:
        drift = self.cache.drift(self.source, self.validators, _store_samples(store))
        if drift is None or not drift.any or self.spec.provider == "local":
            return []  # local edits are expected; only remote sources can drift "behind the same URL"
        pinned = bool(self.spec.revision and re.fullmatch(r"[0-9a-f]{40}", self.spec.revision))
        return [drift_finding(drift, pinned=pinned, max_evidence=max_evidence)]

    def save(self, report: AuditReport, store: FingerprintStore | None) -> None:
        try:
            self.cache.save(self.source, self.config, self.validators, report.model_dump_json(),
                            _store_samples(store))
        except sqlite3.Error as exc:
            log.warning("could not update the fingerprint cache: %s", exc)


def _store_samples(store: FingerprintStore | None) -> Iterator[tuple[str, int | None, str | None]]:
    if store is None:
        return
    content = store.content.view().view(np.int64)
    valid = store.valid.view()
    for i, sid in enumerate(store.sample_ids):
        yield sid, int(content[i]) if valid[i] else None, store.label_of(i)


def _scan(spec: SourceSpec, cfg: ResolvedConfig, adapter: Any, budget: Budget, events: EventSink,
          started: float, cache: _CacheSession | None = None, hooks: ScanHooks | None = None,
          overrides: SplitOverrides | None = None) -> AuditReport:
    detectors = build_detectors(cfg, local=spec.provider == "local") + (list(hooks.extra) if hooks else [])
    extractor = FeatureExtractor(events, workers=cfg.raw.workers, max_bytes=budget.max_member_bytes,
                                 max_pixels=int(cfg.threshold("max_image_pixels")),
                                 fingerprints=cfg.enabled("exact_dups") or cfg.enabled("near_dups"),
                                 minhash=cfg.enabled("near_dups"),
                                 text_min_chars=int(cfg.threshold("text_min_chars")), seed=cfg.raw.seed,
                                 keep_pixels=_combine_wants(detectors))
    tracker = _SplitTracker()
    t_read = time.perf_counter()
    chunks = adapter.iter_chunks()
    if overrides is not None:
        chunks = overrides.apply(chunks)
    try:
        for chunk in chunks:
            extractor.enrich(chunk)
            tracker.observe(chunk)
            for det in detectors:
                det.observe(chunk)
    except BudgetExhausted:
        adapter.complete = False
    finally:
        extractor.close()
    scan_s = time.perf_counter() - t_read

    remote_meta = _remote_meta(spec, adapter, budget, inspect=False) if spec.provider != "local" else None
    bounded = (remote_meta is not None and not remote_meta.is_complete_scan) or (
        spec.provider == "local" and not adapter.complete)
    exp_splits, exp_labels = _expectations(adapter, split_filter_of(adapter))
    ctx = AuditContext(cfg=cfg, split_counts=dict(tracker.counts), events=events.events, bounded=bounded,
                       expected_splits=exp_splits, expected_labels=exp_labels)
    findings: list[Finding] = []
    for det in detectors:
        findings.extend(det.finalize(ctx))
    if hooks is not None:
        hooks.detectors = detectors
        hooks.complete = not bounded
    if overrides is not None:
        adapter.inferences.append(overrides.note())
    findings.extend(_coverage_findings(adapter, remote_meta, budget))
    store = next((d for d in detectors if isinstance(d, FingerprintStore)), None)
    if cache is not None:
        findings.extend(cache.findings(store, cfg.raw.report.max_evidence))
    findings = _post_process(findings, cfg, bounded)

    total = sum(tracker.counts.values())
    if spec.provider == "local":
        badge = CoverageBadge.LOCAL_BOUNDED if bounded else CoverageBadge.LOCAL
    else:
        assert remote_meta is not None
        badge = remote_meta.coverage_badge
    elapsed = time.perf_counter() - started
    report = AuditReport(
        tool_version=__version__,
        generated_at=now_iso(),
        preset=cfg.preset,
        fail_on=cfg.fail_on,
        target=spec.display,
        coverage_badge=badge,
        dataset=DatasetSummary(
            source=spec.display,
            provider=spec.provider,
            modality=adapter.modality.value if adapter.modality else None,
            splits=tracker.summaries(),
            total_samples=total,
            inferences=[scrub_text(n) for n in adapter.inferences],
            columns=_columns(adapter),
        ),
        remote=remote_meta,
        findings=findings,
        perf={"total_seconds": round(elapsed, 3), "scan_seconds": round(scan_s, 3),
              "samples_per_second": round(total / scan_s, 1) if scan_s > 0 else 0.0},
    )
    report = finalize_report(report)
    if cache is not None:
        cache.save(report, store)
    return report


def _combine_wants(detectors: list[Detector]) -> Any:
    """One keep-pixels predicate for the feature extractor: true when any detector wants the pixels."""
    preds = [d.wants for d in detectors if hasattr(d, "wants")]
    if not preds:
        return None
    if len(preds) == 1:
        return preds[0]
    return lambda split, sid: any(p(split, sid) for p in preds)


def split_filter_of(adapter: Any) -> list[str] | None:
    return getattr(adapter, "split_filter", None)


def _expectations(adapter: Any, split_filter: list[str] | None) -> tuple[list[str], int]:
    """Splits/classes the source advertises (from its file listing), used to judge bounded-sample skew."""
    plan = getattr(adapter, "_plan", None)
    if plan is None:
        return [], 0
    splits = [s for s in plan.splits if not split_filter or s in split_filter]
    labels = {t.label for t in plan.sample_tasks if t.label}
    return splits, len(labels)


def _columns(adapter: Any) -> dict[str, str | None]:
    roles = adapter.roles
    if roles is None:
        return {}
    return {k: v for k, v in vars(roles).items() if v}


def code_only_report(target: str, findings: list[Finding], cfg: ResolvedConfig | None = None,
                     started: float | None = None, code_files: int | None = None) -> AuditReport:
    """Report for runs without a dataset scan (static linter and/or loader probe only)."""
    if cfg is not None:
        findings = _post_process(findings, cfg, bounded=False)
    report = AuditReport(
        tool_version=__version__, generated_at=now_iso(), preset=cfg.preset if cfg else "standard",
        fail_on=cfg.fail_on if cfg else Severity.CRITICAL, target=scrub_text(target),
        coverage_badge=CoverageBadge.CODE_ONLY,
        dataset=DatasetSummary(source=scrub_text(target), provider="code"),
        findings=sort_findings(findings),
        code_files_scanned=code_files,
        perf={"total_seconds": round(time.perf_counter() - started, 3)} if started is not None else {},
    )
    return finalize_report(report)


def run_code_checks(cfg: ResolvedConfig, code_paths: list[str] | None,
                    probe: ProbeSpec | None) -> tuple[list[Finding], Any]:
    """Static linter + live probe findings (unprocessed) and the code analysis used for correlation."""
    from datagate.checks.code_static.engine import analyze_code
    from datagate.checks.code_static.rules import normalize_params
    from datagate.checks.loader_probe import run_probe

    findings: list[Finding] = []
    analysis = None
    paths = list(code_paths or cfg.raw.code.paths)
    if paths and cfg.enabled("code_static"):
        analysis = analyze_code(paths, target_columns=cfg.raw.code.target_columns,
                                ignore_rules=cfg.raw.code.ignore_rules, max_evidence=cfg.raw.report.max_evidence)
        findings += analysis.findings
    if probe is not None and cfg.enabled("probe"):
        norms: list[tuple[str, list[float], list[float]]] = []
        for facts in analysis.facts if analysis else []:
            for p in facts.pipelines:
                _, params = normalize_params(p, facts.constants)
                if params:
                    norms.append((f"{facts.path}:{p.line}", list(params[0]), list(params[1])))
        res = run_probe(probe.target, batches=probe.batches, pythonpath=probe.pythonpath, kwargs=probe.kwargs,
                        timeout=probe.timeout, allow_gpu=probe.allow_gpu, extra_norms=norms)
        findings += res.findings
    return findings, analysis


def attach_code_findings(report: AuditReport, cfg: ResolvedConfig, code_paths: list[str] | None,
                         probe: ProbeSpec | None) -> AuditReport:
    from datagate.reporting.correlate import correlate

    t0 = time.perf_counter()
    extra, analysis = run_code_checks(cfg, code_paths, probe)
    elapsed = round(time.perf_counter() - t0, 3)
    report.perf["code_and_probe_seconds"] = elapsed
    report.perf["total_seconds"] = round(report.perf.get("total_seconds", 0.0) + elapsed, 3)
    if analysis is not None:
        report.code_files_scanned = len(analysis.files)
    if not extra and analysis is None:
        return report
    merged = correlate([*report.findings, *_post_process(extra, cfg, bounded=False)], analysis)
    report.findings = sort_findings(merged)
    return finalize_report(report)


def finalize_report(report: AuditReport) -> AuditReport:
    counts = Counter(f.severity.value for f in report.findings)
    report.counts_by_severity = {s.value: counts.get(s.value, 0) for s in Severity}
    worst = report.worst_severity()
    report.exit_code = EXIT_FINDINGS if worst is not None and worst.rank >= report.fail_on.rank else EXIT_OK
    return report


def _post_process(findings: list[Finding], cfg: ResolvedConfig, bounded: bool) -> list[Finding]:
    disabled = set(cfg.raw.checks.disable)
    overrides = cfg.raw.checks.severity_overrides
    out = []
    for f in findings:
        if f.rule_code in disabled:
            continue
        update: dict[str, Any] = {}
        if f.rule_code in overrides:
            update["severity"] = overrides[f.rule_code]
        if bounded and f.category.value not in ("pipeline_code", "loader_runtime", "remote_coverage"):
            update["confidence_basis"] = ConfidenceBasis.BOUNDED_ESTIMATE
        update["summary"] = scrub_text(f.summary)
        out.append(f.model_copy(update=update))
    return sort_findings(out)


def _remote_meta(spec: SourceSpec, adapter: Any, budget: Budget, *, inspect: bool) -> RemoteMeta:
    info = adapter.info
    modes = dict(info.access_modes)
    if inspect:
        mode = AccessMode.INSPECT_ONLY
    elif modes:
        mode = max(modes.values(), key=lambda m: m.weakness)
    else:
        mode = AccessMode.STREAM
    complete = (not inspect) and adapter.complete and not budget.exhausted
    if inspect:
        badge, note = CoverageBadge.METADATA, "Only listings, sizes and file footers were read; no samples."
    elif complete:
        badge, note = CoverageBadge.FULL, "Every file and sample was streamed; findings are exact."
    else:
        reason = budget.exhausted_reason or "scan stopped early"
        badge = CoverageBadge.BOUNDED
        note = (f"Scan stopped at the {reason}; {budget.samples_scanned} samples / "
                f"{budget.bytes_transferred / MB:.1f} MB read. Ratios are estimates from this sample.")
    return RemoteMeta(
        source_url=spec.display,
        provider=spec.provider,
        access_mode=mode,
        total_remote_bytes=info.total_bytes,
        bytes_transferred=budget.bytes_transferred,
        samples_scanned=budget.samples_scanned,
        is_complete_scan=complete,
        coverage_badge=badge,
        coverage_note=note,
        files_scanned=getattr(adapter, "files_scanned", 0),
        files_total=getattr(adapter, "files_total", None),
        per_file_access=modes,
    )


def _coverage_findings(adapter: Any, meta: RemoteMeta | None, budget: Budget) -> list[Finding]:
    out = []
    if meta is not None and not meta.is_complete_scan:
        out.append(make_finding(
            "REMOTE_BOUNDED_SCAN", meta.coverage_note, affected_count=meta.samples_scanned,
            details={"bytes_transferred": meta.bytes_transferred, "samples_scanned": meta.samples_scanned,
                     "total_remote_bytes": meta.total_remote_bytes, "reason": budget.exhausted_reason},
            scope=Scope(file=meta.source_url)))
    if meta is not None and adapter.info.range_supported is False:
        out.append(make_finding(
            "REMOTE_RANGE_UNSUPPORTED", "host ignored HTTP Range requests; files were streamed or staged",
            affected_count=1, scope=Scope(file=meta.source_url)))
    return out


# ---- inspect-only ---------------------------------------------------------------------------
def _inspect_report(spec: SourceSpec, cfg: ResolvedConfig, adapter: Any, budget: Budget,
                    client: HttpClient | None, started: float) -> AuditReport:
    manifest: DatasetManifest = adapter.describe(read_footers=True) if hasattr(adapter, "describe") else \
        DatasetManifest(provider=spec.provider, root=spec.display)
    bps = _measure_throughput(adapter, client) if client is not None else None
    total = manifest.total_bytes
    planned = None
    if total is not None:
        planned = total if cfg.max_download_bytes is None or cfg.remote_mode == "full-stream" \
            else min(total, cfg.max_download_bytes)
    manifest.scan_plan = ScanPlan(
        max_samples=cfg.max_samples if spec.provider != "local" else cfg.explicit_max_samples,
        max_download_mb=(cfg.max_download_bytes / MB) if cfg.max_download_bytes and spec.provider != "local" else None,
        planned_bytes=planned,
        measured_bytes_per_sec=round(bps, 1) if bps else None,
        estimated_seconds_bounded=round(planned / bps, 1) if planned is not None and bps else None,
        estimated_seconds_full=round(total / bps, 1) if total is not None and bps else None,
    )
    manifest.inferences = [scrub_text(n) for n in manifest.inferences]
    remote_meta = _remote_meta(spec, adapter, budget, inspect=True) if spec.provider != "local" else None
    report = AuditReport(
        tool_version=__version__,
        generated_at=now_iso(),
        preset=cfg.preset,
        fail_on=cfg.fail_on,
        target=spec.display,
        coverage_badge=CoverageBadge.METADATA,
        dataset=DatasetSummary(source=spec.display, provider=spec.provider, inferences=manifest.inferences),
        remote=remote_meta,
        manifest=manifest,
        perf={"total_seconds": round(time.perf_counter() - started, 3)},
    )
    return finalize_report(report)


def _measure_throughput(adapter: Any, client: HttpClient) -> float | None:
    tree = getattr(adapter, "tree", None)
    if tree is None or not hasattr(tree, "url_of"):
        return None
    entries = [e for e in tree.walk() if e.size]
    if not entries:
        return None
    biggest = max(entries, key=lambda e: e.size or 0)
    n = min(64 * 1024, biggest.size or 0)
    try:
        if not tree.range_ok(biggest.path):
            return None
        t0 = time.perf_counter()
        fetcher = getattr(tree, "client", None) or client  # cloud trees read through their own fsspec client
        fetcher.fetch_range(tree.url_of(biggest.path), 0, n - 1)
        dt = max(time.perf_counter() - t0, 1e-6)
        return n / dt
    except (RemoteAccessError, BudgetExhausted):
        return None
