"""Temporal leakage: evaluation rows inside/before the training time range; overlapping time windows."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from datagate.checks.base import AuditContext, Detector
from datagate.connectors.layout import order_splits
from datagate.core.determinism import h64
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import Modality, SampleChunk

_FORMATS = ("%Y/%m/%d", "%Y/%m/%d %H:%M:%S", "%d.%m.%Y", "%Y%m%d", "%m/%d/%Y", "%m/%d/%Y %H:%M")


def _parse_one(v: Any) -> float:
    if v is None:
        return np.nan
    if isinstance(v, bool):
        return np.nan
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).timestamp()
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day, tzinfo=timezone.utc).timestamp()
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return np.nan
        try:
            return _parse_one(datetime.fromisoformat(s.replace("Z", "+00:00")))
        except ValueError:
            pass
        for fmt in _FORMATS:
            try:
                return _parse_one(datetime.strptime(s, fmt))
            except ValueError:
                continue
        try:
            return float(s)
        except ValueError:
            return np.nan
    return np.nan


def to_epoch(arr: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Convert a column to float seconds (timestamps/dates) or plain floats (numeric time indices)."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    t = arr.type
    try:
        if pa.types.is_timestamp(t) or pa.types.is_date(t):
            us = pc.cast(pc.cast(arr, pa.timestamp("us")), pa.int64())
            return np.asarray(us.to_numpy(zero_copy_only=False), dtype=np.float64) / 1e6
        if pa.types.is_integer(t) or pa.types.is_floating(t):
            return np.asarray(pc.cast(arr, pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64)
        if pa.types.is_string(t) or pa.types.is_large_string(t):
            try:
                us = pc.cast(pc.cast(arr, pa.timestamp("us")), pa.int64())
                return np.asarray(us.to_numpy(zero_copy_only=False), dtype=np.float64) / 1e6
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                pass
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        pass
    return np.fromiter((_parse_one(v) for v in arr.to_pylist()), dtype=np.float64, count=len(arr))


def fmt_time(x: float, numeric: bool) -> str:
    if numeric:
        return f"{x:g}"
    try:
        return datetime.fromtimestamp(x, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return f"{x:g}"


class _SplitTimes:
    def __init__(self) -> None:
        self.t: list[np.ndarray] = []
        self.g: list[np.ndarray] = []
        self.ws: list[np.ndarray] = []
        self.we: list[np.ndarray] = []
        self.ids: list[str] = []
        self.rows = 0

    def cat(self, name: str) -> np.ndarray:
        parts = getattr(self, name)
        return np.concatenate(parts) if parts else np.empty(0)


class TemporalDetector(Detector):
    group = "temporal_group"
    rules = ("TEMPORAL_OVERLAP", "TEMPORAL_WINDOW_OVERLAP")

    def __init__(self, *, high_ratio: float, min_parse_ratio: float, window_start: str | None,
                 window_end: str | None, explicit_timestamp: bool) -> None:
        self.high_ratio = high_ratio
        self.min_parse_ratio = min_parse_ratio
        self.window_start = window_start
        self.window_end = window_end
        self.explicit = explicit_timestamp
        self.splits: dict[str, _SplitTimes] = {}
        self.ts_col: str | None = None
        self.modality: Modality | None = None
        self.numeric_time = False
        self.has_groups = False

    def observe(self, chunk: SampleChunk) -> None:
        table = chunk.table
        if table is None:
            return
        names = table.column_names
        ts = chunk.roles.timestamp
        has_ts = ts is not None and ts in names
        has_win = bool(self.window_start and self.window_end and self.window_start in names
                       and self.window_end in names)
        if not has_ts and not has_win:
            return
        self.modality = self.modality or chunk.modality
        st = self.splits.setdefault(chunk.split, _SplitTimes())
        st.rows += len(chunk)
        st.ids.extend(chunk.sample_ids)
        if has_ts:
            assert ts is not None
            self.ts_col = ts
            col = table.column(names.index(ts))
            if pa.types.is_integer(col.type) or pa.types.is_floating(col.type):
                self.numeric_time = True
            st.t.append(to_epoch(col))
            if chunk.group_ids is not None:
                self.has_groups = True
                st.g.append(np.fromiter((h64(str(v)) if v is not None else 0 for v in chunk.group_ids),
                                        dtype=np.uint64, count=len(chunk)))
        if has_win:
            st.ws.append(to_epoch(table.column(names.index(self.window_start))))
            st.we.append(to_epoch(table.column(names.index(self.window_end))))

    # ---------------------------------------------------------------------------------------
    def finalize(self, ctx: AuditContext) -> list[Finding]:
        order = order_splits(list(self.splits))
        if len(order) < 2:
            return []
        out: list[Finding] = []
        if self.ts_col is not None:
            out += self._point_overlap(order, ctx)
        if self.window_start and self.window_end:
            out += self._window_overlap(order, ctx)
        return out

    def _point_overlap(self, order: list[str], ctx: AuditContext) -> list[Finding]:
        times = {s: self.splits[s].cat("t") for s in order}
        parsed = sum(int(np.isfinite(t).sum()) for t in times.values())
        total = sum(len(t) for t in times.values())
        if total == 0 or parsed / total < self.min_parse_ratio:
            return []
        ref = order[0]
        t_ref = times[ref]
        fin_ref = np.isfinite(t_ref)
        if not fin_ref.any():
            return []
        grouped = self.has_groups and self.modality == Modality.TIMESERIES
        out: list[Finding] = []
        strong = self.explicit or self.modality == Modality.TIMESERIES
        ref_overlap_ratio = 0.0
        for ev_split in order[1:]:
            t_ev = times[ev_split]
            fin = np.isfinite(t_ev)
            if not fin.any():
                continue
            if grouped:
                g_ref = self.splits[ref].cat("g")[fin_ref]
                g_ev = self.splits[ev_split].cat("g")
                bound = _group_max(g_ref, t_ref[fin_ref], g_ev)
            else:
                bound = np.full(len(t_ev), np.nanmax(t_ref))
            mask = fin & (t_ev <= bound)
            n_bad = int(mask.sum())
            if not n_bad:
                continue
            ratio = n_bad / int(fin.sum())
            ref_overlap_ratio = max(ref_overlap_ratio, ratio)
            out.append(self._finding(ref, ev_split, t_ref[fin_ref], t_ev, mask, ratio, grouped, strong, ctx))
        # chronological order among evaluation splits (val before test) when train/eval looks time-split
        evals = [s for s in order[1:] if np.isfinite(times[s]).any()]
        if len(evals) >= 2 and ref_overlap_ratio <= self.high_ratio:
            a, b = evals[0], evals[1]
            t_a, t_b = times[a], times[b]
            fin = np.isfinite(t_b)
            mask = fin & (t_b <= np.nanmax(t_a))
            if mask.any():
                ratio = int(mask.sum()) / int(fin.sum())
                out.append(self._finding(a, b, t_a[np.isfinite(t_a)], t_b, mask, ratio, False, strong, ctx,
                                         severity=Severity.WARN))
        return out

    def _finding(self, ref: str, ev_split: str, t_ref: np.ndarray, t_ev: np.ndarray, mask: np.ndarray,
                 ratio: float, grouped: bool, strong: bool, ctx: AuditContext,
                 severity: Severity | None = None) -> Finding:
        n_bad = int(mask.sum())
        ids = self.splits[ev_split].ids
        bad_idx = np.nonzero(mask)[0]
        bad_idx = bad_idx[np.argsort(t_ev[bad_idx], kind="stable")][: ctx.max_evidence]
        num = self.numeric_time
        ev = [Evidence(sample_id=ids[i], split=ev_split,
                       detail=f"{self.ts_col}={fmt_time(float(t_ev[i]), num)}") for i in bad_idx.tolist()]
        sev = severity
        notes: dict[str, Any] = {}
        if sev is None:
            sev = Severity.HIGH if ratio > self.high_ratio else Severity.WARN
            if not strong and sev == Severity.HIGH:
                sev = Severity.WARN
                notes["note"] = ("timestamp column was inferred and the data is not a time series; if this is not "
                                 "a forecasting task a random split may be intended")
        q = np.nanquantile(t_ev, [0.0, 0.5, 1.0])
        details = {
            "timestamp_column": self.ts_col,
            "reference_split": ref,
            "reference_range": [fmt_time(float(np.nanmin(t_ref)), num), fmt_time(float(np.nanmax(t_ref)), num)],
            "eval_range": [fmt_time(float(q[0]), num), fmt_time(float(q[2]), num)],
            "eval_median": fmt_time(float(q[1]), num),
            "per_group": grouped,
            **notes,
        }
        what = "per series, " if grouped else ""
        return make_finding(
            "TEMPORAL_OVERLAP",
            f"{n_bad} {ev_split} rows ({ratio:.1%}) are timestamped at or before the end of the {ref} period "
            f"({what}{self.ts_col} <= {details['reference_range'][1]})",
            affected_count=n_bad, total=int(np.isfinite(t_ev).sum()), evidence=ev, severity=sev,
            scope=Scope(splits=(ref, ev_split), column=self.ts_col), details=details, max_evidence=ctx.max_evidence,
        )

    def _window_overlap(self, order: list[str], ctx: AuditContext) -> list[Finding]:
        ref = order[0]
        rs, re_ = self.splits[ref].cat("ws"), self.splits[ref].cat("we")
        ok = np.isfinite(rs) & np.isfinite(re_)
        if not ok.any():
            return []
        starts, ends = _merge_intervals(rs[ok], re_[ok])
        out: list[Finding] = []
        num = self.numeric_time
        for ev_split in order[1:]:
            s, e = self.splits[ev_split].cat("ws"), self.splits[ev_split].cat("we")
            fin = np.isfinite(s) & np.isfinite(e)
            if not fin.any():
                continue
            pos = np.searchsorted(starts, e, side="right") - 1  # last train interval starting <= eval end
            hit = fin & (pos >= 0) & (ends[np.clip(pos, 0, None)] >= s)
            n = int(hit.sum())
            if not n:
                continue
            ids = self.splits[ev_split].ids
            ev = [Evidence(sample_id=ids[i], split=ev_split,
                           detail=f"[{fmt_time(float(s[i]), num)}, {fmt_time(float(e[i]), num)}]")
                  for i in np.nonzero(hit)[0][: ctx.max_evidence].tolist()]
            out.append(make_finding(
                "TEMPORAL_WINDOW_OVERLAP",
                f"{n} {ev_split} windows overlap {ref} windows ({self.window_start}..{self.window_end})",
                affected_count=n, total=int(fin.sum()), evidence=ev,
                scope=Scope(splits=(ref, ev_split), column=f"{self.window_start}..{self.window_end}"),
                details={"reference_intervals_merged": len(starts)}, max_evidence=ctx.max_evidence,
            ))
        return out


def _group_max(g_ref: np.ndarray, t_ref: np.ndarray, g_ev: np.ndarray) -> np.ndarray:
    """Per eval row: max reference timestamp of the same group (-inf if the group is absent)."""
    if len(g_ref) == 0:
        return np.full(len(g_ev), -np.inf)
    order = np.lexsort((t_ref, g_ref))
    g_sorted, t_sorted = g_ref[order], t_ref[order]
    last = np.r_[np.nonzero(np.diff(g_sorted))[0], len(g_sorted) - 1]
    keys, maxes = g_sorted[last], t_sorted[last]
    pos = np.searchsorted(keys, g_ev)
    pos_c = np.clip(pos, 0, len(keys) - 1)
    found = (pos < len(keys)) & (keys[pos_c] == g_ev)
    return np.where(found, maxes[pos_c], -np.inf)


def _merge_intervals(s: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(s, kind="stable")
    s, e = s[order], np.maximum(e[order], s[order])
    starts, ends = [s[0]], [e[0]]
    for a, b in zip(s[1:].tolist(), e[1:].tolist(), strict=True):
        if a <= ends[-1]:
            ends[-1] = max(ends[-1], b)
        else:
            starts.append(a)
            ends.append(b)
    return np.asarray(starts), np.asarray(ends)
