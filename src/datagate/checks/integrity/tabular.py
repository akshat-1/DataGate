"""Tabular integrity via streaming per-column statistics: NaN/Inf, constant & all-null columns, labels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from datagate.checks.base import AuditContext, Detector, EvidenceBag
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import SampleChunk


@dataclass
class ColumnStats:
    rows: int = 0
    nulls: int = 0
    nan: EvidenceBag = field(default_factory=lambda: EvidenceBag(30))
    inf: EvidenceBag = field(default_factory=lambda: EvidenceBag(30))
    first: Any = None
    has_first: bool = False
    multi: bool = False


def _scalar_type(t: pa.DataType) -> bool:
    return (pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_string(t)
            or pa.types.is_large_string(t) or pa.types.is_boolean(t) or pa.types.is_temporal(t)
            or pa.types.is_decimal(t) or pa.types.is_dictionary(t) or pa.types.is_null(t))


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v))


class TabularDetector(Detector):
    group = "integrity"
    rules = ("NAN_INF_VALUES", "CONSTANT_FEATURE", "ALL_NULL_COLUMN", "MISSING_LABEL")

    def __init__(self, missing_label_high_ratio: float) -> None:
        self.high_ratio = missing_label_high_ratio
        self.cols: dict[str, ColumnStats] = {}
        self.col_order: list[str] = []
        self.label_col: str | None = None
        self.missing = EvidenceBag()
        self.labelled_seen = 0
        self.rows_seen = 0

    def observe(self, chunk: SampleChunk) -> None:
        if chunk.labels is not None:
            for sid, lab in zip(chunk.sample_ids, chunk.labels, strict=True):
                self.labelled_seen += 1
                if _is_missing(lab):
                    self.missing.add(sid, chunk.split, "label is missing")
        if chunk.table is None:
            return
        table = chunk.table
        roles = chunk.roles
        self.label_col = self.label_col or roles.label
        skip = {roles.text, roles.image, roles.id, roles.split}
        self.rows_seen += table.num_rows
        seen_names: set[str] = set()
        ids = np.asarray(chunk.sample_ids, dtype=object)
        for i, name in enumerate(table.column_names):
            if name in skip or name in seen_names:
                continue
            seen_names.add(name)
            arr = table.column(i)
            if not _scalar_type(arr.type):
                continue
            if pa.types.is_dictionary(arr.type):
                arr = pc.cast(arr, arr.type.value_type)
            st = self.cols.get(name)
            if st is None:
                st = self.cols[name] = ColumnStats()
                self.col_order.append(name)
            st.rows += len(arr)
            st.nulls += arr.null_count
            valid = arr.drop_null()
            is_numeric = pa.types.is_floating(arr.type) or pa.types.is_integer(arr.type)
            if is_numeric and arr.null_count and name != roles.label:
                null_mask = pc.is_null(arr)
                for j in np.flatnonzero(null_mask.to_numpy(zero_copy_only=False)):
                    st.nan.add(str(ids[j]), chunk.split, f"{name}=missing")
            if pa.types.is_floating(arr.type):
                nan_mask = pc.fill_null(pc.is_nan(arr), False)
                inf_mask = pc.fill_null(pc.is_inf(arr), False)
                is_label = name == roles.label
                for bag, mask, what in ((st.nan, nan_mask, "NaN"), (st.inf, inf_mask, "Inf")):
                    if is_label and what == "NaN":
                        continue  # NaN labels are reported as MISSING_LABEL
                    if pc.any(mask).as_py():
                        for j in np.flatnonzero(mask.to_numpy(zero_copy_only=False)):
                            bag.add(str(ids[j]), chunk.split, f"{name}={what}")
                if len(valid):
                    valid = valid.filter(pc.invert(pc.is_nan(valid)))
            if not st.multi and len(valid):
                if pc.count_distinct(valid).as_py() > 1:
                    st.multi = True
                else:
                    v = valid[0].as_py()
                    if not st.has_first:
                        st.first, st.has_first = v, True
                    elif v != st.first:
                        st.multi = True

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        out: list[Finding] = []
        if self.missing.count:
            ratio = self.missing.count / max(self.labelled_seen, 1)
            sev = Severity.HIGH if ratio > self.high_ratio else Severity.WARN
            out.append(make_finding(
                "MISSING_LABEL", f"{self.missing.count} sample(s) have no target label ({ratio:.1%})",
                affected_count=self.missing.count, total=self.labelled_seen, severity=sev,
                evidence=[Evidence(sample_id=s, split=sp, detail=d) for s, sp, d in self.missing.items],
                scope=Scope(splits=tuple(sorted(self.missing.splits)), column=self.label_col),
                max_evidence=ctx.max_evidence))
        constant, all_null = [], []
        for name in self.col_order:
            st = self.cols[name]
            for bag, what in ((st.nan, "NaN"), (st.inf, "Inf")):
                if bag.count:
                    sev = Severity.HIGH if name == self.label_col else Severity.WARN
                    out.append(make_finding(
                        "NAN_INF_VALUES",
                        f"column '{name}' has {bag.count} {'NaN/missing' if what == 'NaN' else what} value(s)",
                        affected_count=bag.count, total=st.rows, severity=sev,
                        evidence=[Evidence(sample_id=s, split=sp, detail=d) for s, sp, d in bag.items],
                        scope=Scope(splits=tuple(sorted(bag.splits)), column=f"{name}:{what}"),
                        details={"column": name, "kind": what}, max_evidence=ctx.max_evidence))
            if st.rows and st.nulls == st.rows:
                all_null.append(name)
            elif st.rows >= 2 and st.has_first and not st.multi and name != self.label_col:
                constant.append((name, st.first))
        if constant:
            out.append(make_finding(
                "CONSTANT_FEATURE",
                f"{len(constant)} column(s) have a single distinct value: "
                + ", ".join(n for n, _ in constant[:8]) + ("…" if len(constant) > 8 else ""),
                affected_count=len(constant),
                evidence=[Evidence(sample_id=n, detail=f"constant value {v!r}"[:120]) for n, v in constant],
                details={"columns": [n for n, _ in constant]}, max_evidence=ctx.max_evidence))
        if all_null:
            out.append(make_finding(
                "ALL_NULL_COLUMN", f"{len(all_null)} column(s) contain only nulls: {', '.join(all_null[:8])}",
                affected_count=len(all_null), evidence=[Evidence(sample_id=n) for n in all_null],
                details={"columns": all_null}, max_evidence=ctx.max_evidence))
        return out
