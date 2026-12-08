"""Schema consistency across splits and header hygiene."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import pyarrow as pa

from datagate.checks.base import AuditContext, Detector
from datagate.connectors.layout import order_splits
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import SampleChunk

_UNNAMED = re.compile(r"^(Unnamed:? ?_?\d+|column\d+|_c\d+)$", re.I)
_NUMERIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def type_family(t: pa.DataType) -> str:
    if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
        return "numeric"
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return "string"
    if pa.types.is_boolean(t):
        return "bool"
    if pa.types.is_temporal(t):
        return "temporal"
    if pa.types.is_null(t):
        return "null"
    if pa.types.is_dictionary(t):
        return type_family(t.value_type)
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return "binary"
    return "nested"


class SchemaDetector(Detector):
    group = "schema"
    rules = ("SCHEMA_MISMATCH", "HEADER_ISSUE", "POSSIBLY_HEADERLESS")

    def __init__(self) -> None:
        self.families: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self.col_order: dict[str, list[str]] = defaultdict(list)
        self.files_checked: set[str] = set()
        self.header_issues: list[Evidence] = []
        self.headerless: list[Evidence] = []

    def observe(self, chunk: SampleChunk) -> None:
        if chunk.table is None:
            return
        names = chunk.table.column_names
        if chunk.source_file not in self.files_checked:
            self.files_checked.add(chunk.source_file)
            self._check_header(chunk.source_file, names)
        fam = self.families[chunk.split]
        for f in chunk.table.schema:
            if f.name not in fam:
                self.col_order[chunk.split].append(f.name)
            family = type_family(f.type)
            if family != "null":
                fam[f.name][family] += chunk.table.num_rows
            else:
                fam[f.name]  # register presence

    def _check_header(self, file: str, names: list[str]) -> None:
        dupes = sorted(n for n, c in Counter(names).items() if c > 1)
        empty = [n for n in names if not n.strip()]
        unnamed = [n for n in names if _UNNAMED.match(n.strip())]
        problems = []
        if dupes:
            problems.append(f"duplicate names {dupes}")
        if empty:
            problems.append(f"{len(empty)} empty name(s)")
        if unnamed:
            problems.append(f"auto-generated names {unnamed[:5]}")
        if problems:
            self.header_issues.append(Evidence(sample_id=file, path=file, detail="; ".join(problems)))
        if len(names) >= 2 and all(_NUMERIC.match(n.strip()) for n in names):
            self.headerless.append(Evidence(sample_id=file, path=file, detail=f"header looks like data: {names[:6]}"))

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        out: list[Finding] = []
        if self.header_issues:
            out.append(make_finding("HEADER_ISSUE", f"{len(self.header_issues)} file(s) have problematic headers",
                                    affected_count=len(self.header_issues), evidence=self.header_issues,
                                    max_evidence=ctx.max_evidence))
        if self.headerless:
            out.append(make_finding("POSSIBLY_HEADERLESS",
                                    f"{len(self.headerless)} file(s) may be missing a header row",
                                    affected_count=len(self.headerless), evidence=self.headerless,
                                    max_evidence=ctx.max_evidence))
        splits = order_splits(list(self.families))
        if len(splits) < 2:
            return out
        ref = "train" if "train" in splits else splits[0]
        ref_cols = self.families[ref]
        for split in splits:
            if split == ref:
                continue
            cols = self.families[split]
            missing = [c for c in self.col_order[ref] if c not in cols]
            extra = [c for c in self.col_order[split] if c not in ref_cols]
            if missing or extra:
                parts = []
                if missing:
                    parts.append(f"missing {missing[:6]}")
                if extra:
                    parts.append(f"extra {extra[:6]}")
                out.append(make_finding(
                    "SCHEMA_MISMATCH", f"'{split}' columns differ from '{ref}': " + "; ".join(parts),
                    affected_count=len(missing) + len(extra), severity=Severity.HIGH,
                    evidence=[Evidence(sample_id=c, split=split, detail=f"missing in {split}") for c in missing]
                    + [Evidence(sample_id=c, split=split, detail=f"not in {ref}") for c in extra],
                    scope=Scope(splits=(ref, split), column="*columns*"),
                    details={"reference": ref, "missing": missing, "extra": extra}, max_evidence=ctx.max_evidence))
            drift = {}
            for c in self.col_order[ref]:
                if c in cols and ref_cols[c] and cols[c]:
                    a = ref_cols[c].most_common(1)[0][0]
                    b = cols[c].most_common(1)[0][0]
                    if a != b:
                        drift[c] = [a, b]
            if drift:
                out.append(make_finding(
                    "SCHEMA_MISMATCH",
                    f"'{split}' column types differ from '{ref}': "
                    + ", ".join(f"{c} ({a}→{b})" for c, (a, b) in list(drift.items())[:6]),
                    affected_count=len(drift), severity=Severity.WARN,
                    evidence=[Evidence(sample_id=c, split=split, detail=f"{a} in {ref}, {b} in {split}")
                              for c, (a, b) in drift.items()],
                    scope=Scope(splits=(ref, split), column="*types*"),
                    details={"reference": ref, "type_drift": drift}, max_evidence=ctx.max_evidence))
        return out
