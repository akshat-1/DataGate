"""Canonical, versioned data contracts shared by every DataGate module."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"


class Severity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self]

    @classmethod
    def parse(cls, value: str | Severity) -> Severity:
        if isinstance(value, Severity):
            return value
        try:
            return cls(value.strip().upper())
        except ValueError as exc:
            raise ValueError(f"unknown severity {value!r}; expected one of INFO, WARN, HIGH, CRITICAL") from exc


_SEVERITY_RANK = {Severity.INFO: 0, Severity.WARN: 1, Severity.HIGH: 2, Severity.CRITICAL: 3}


class Category(str, Enum):
    INTEGRITY = "integrity"
    LEAKAGE = "leakage"
    DISTRIBUTION = "distribution"
    PIPELINE_CODE = "pipeline_code"
    LOADER_RUNTIME = "loader_runtime"
    REMOTE_COVERAGE = "remote_coverage"


class ConfidenceBasis(str, Enum):
    EXACT_OBSERVED = "exact_observed"
    BOUNDED_ESTIMATE = "bounded_estimate"


class AccessMode(str, Enum):
    STREAM = "stream"
    RANGE_READ = "range_read"
    BOUNDED_TEMP = "bounded_temp"
    INSPECT_ONLY = "inspect_only"

    @property
    def weakness(self) -> int:
        return {"stream": 0, "range_read": 1, "bounded_temp": 2, "inspect_only": 3}[self.value]


class CoverageBadge(str, Enum):
    FULL = "Remote Full Stream"
    BOUNDED = "Remote Bounded Sample"
    METADATA = "Metadata Only"
    LOCAL = "Local Full Scan"
    LOCAL_BOUNDED = "Local Bounded Sample"
    CODE_ONLY = "Code Only"  # pipeline linter / loader probe without a dataset scan


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Evidence(_Frozen):
    sample_id: str
    split: str | None = None
    path: str | None = None
    detail: str | None = None
    thumbnail: str | None = None  # data: URI, only for local/fetched bytes
    related_sample_id: str | None = None  # the other half of a duplicate / near-duplicate pair
    related_split: str | None = None
    related_thumbnail: str | None = None


class CodeLocation(_Frozen):
    file: str
    line: int
    col: int = 0
    snippet: str | None = None


class Scope(_Frozen):
    splits: tuple[str, ...] = ()
    column: str | None = None
    file: str | None = None

    def key(self) -> str:
        return f"{','.join(self.splits)}|{self.column or ''}|{self.file or ''}"


class Finding(_Frozen):
    finding_id: str
    rule_code: str
    category: Category
    severity: Severity
    confidence_basis: ConfidenceBasis
    summary: str
    affected_count: int
    affected_ratio: float | None
    evidence_samples: tuple[Evidence, ...] = ()
    recommended_fix: str
    scope: Scope = Field(default_factory=Scope)
    details: dict[str, Any] = Field(default_factory=dict)
    locations: tuple[CodeLocation, ...] = ()


class RemoteMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_url: str
    provider: str
    access_mode: AccessMode
    total_remote_bytes: int | None = None
    bytes_transferred: int = 0
    samples_scanned: int = 0
    is_complete_scan: bool = False
    coverage_badge: CoverageBadge = CoverageBadge.METADATA
    coverage_note: str = ""
    files_scanned: int = 0
    files_total: int | None = None
    per_file_access: dict[str, AccessMode] = Field(default_factory=dict)


class ManifestFile(BaseModel):
    path: str
    size: int | None = None
    format: str
    split: str | None = None
    rows: int | None = None
    row_groups: int | None = None
    columns: list[str] | None = None


class ScanPlan(BaseModel):
    max_samples: int | None = None
    max_download_mb: float | None = None
    planned_bytes: int | None = None
    measured_bytes_per_sec: float | None = None
    estimated_seconds_bounded: float | None = None
    estimated_seconds_full: float | None = None


class DatasetManifest(BaseModel):
    provider: str
    root: str
    files: list[ManifestFile] = Field(default_factory=list)
    splits: list[str] = Field(default_factory=list)
    total_bytes: int | None = None
    total_rows: int | None = None
    image_files: int = 0
    inferences: list[str] = Field(default_factory=list)
    scan_plan: ScanPlan | None = None


class SplitSummary(BaseModel):
    name: str
    samples: int = 0
    modality: str | None = None
    label_counts: dict[str, int] = Field(default_factory=dict)
    label_counts_truncated: bool = False
    columns: dict[str, str] = Field(default_factory=dict)  # column -> Arrow type, for tabular/text tables


class DatasetSummary(BaseModel):
    source: str
    provider: str
    modality: str | None = None
    splits: list[SplitSummary] = Field(default_factory=list)
    total_samples: int = 0
    inferences: list[str] = Field(default_factory=list)
    columns: dict[str, str | None] = Field(default_factory=dict)


class AuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    tool_version: str
    generated_at: str
    preset: str
    fail_on: Severity
    target: str
    coverage_badge: CoverageBadge
    dataset: DatasetSummary
    remote: RemoteMeta | None = None
    manifest: DatasetManifest | None = None
    findings: list[Finding] = Field(default_factory=list)
    counts_by_severity: dict[str, int] = Field(default_factory=dict)
    exit_code: int = 0
    code_files_scanned: int | None = None  # Python files the static linter parsed (None: linter not run)
    perf: dict[str, float] = Field(default_factory=dict)

    def worst_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)
