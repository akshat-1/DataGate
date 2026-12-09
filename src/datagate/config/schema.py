"""`.datagate.yaml` schema (strict: unknown keys are rejected)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from datagate.core.models import Severity


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Strict):
    splits: dict[str, str] | None = None  # split name -> path (relative to the dataset root)
    split_column: str | None = None
    label_column: str | None = None
    text_column: str | None = None
    image_column: str | None = None
    id_column: str | None = None
    group_column: str | None = None
    timestamp_column: str | None = None
    window_start_column: str | None = None
    window_end_column: str | None = None
    group_pattern: str | None = None  # regex with one group, applied to file names (image/text files)
    manifest: str | None = None
    split_manifest: str | None = None  # `datagate fix` splits_manifest.csv, applied virtually (files are untouched)
    exclude_ids: str | None = None  # `datagate fix` exclude_ids.json, applied virtually


class RemoteConfig(_Strict):
    mode: Literal["bounded", "full-stream", "inspect-only"] = "bounded"
    max_samples: int | None = None  # None -> preset default
    max_download_mb: float | None = None
    files: list[str] = Field(default_factory=list)
    max_member_mb: float = 1024
    max_row_kb: float = 1024
    max_compression_ratio: float = 200
    timeout_s: float = 30
    anon: bool = False  # cloud buckets: read public data without credentials


class ChecksConfig(_Strict):
    disable: list[str] = Field(default_factory=list)
    severity_overrides: dict[str, Severity] = Field(default_factory=dict)


class CodeConfig(_Strict):
    paths: list[str] = Field(default_factory=list)
    target_columns: list[str] = Field(default_factory=list)
    ignore_rules: list[str] = Field(default_factory=list)


class SemanticConfig(_Strict):
    """Opt-in embedding analyses (`datagate[semantic]`): semantic leaks, outliers, shift, label noise."""

    enabled: bool = False
    encoder: Literal["fastembed", "hashing"] = "fastembed"
    text_model: str = "BAAI/bge-small-en-v1.5"
    image_model: str = "Qdrant/clip-ViT-B-32-vision"
    embeddings: str | None = None  # precomputed .parquet (sample_id + embedding) or .npz (ids + embeddings)
    label_noise: bool = False
    max_train: int = Field(default=20_000, ge=10)
    max_eval: int = Field(default=5_000, ge=10)
    model_cache_dir: str | None = None


ReportFormat = Literal["terminal", "json", "sarif", "html"]


def _default_formats() -> list[ReportFormat]:
    return ["terminal"]


class ReportConfig(_Strict):
    formats: list[ReportFormat] = Field(default_factory=_default_formats)
    max_evidence: int = 20
    embed_thumbnails: bool = True


class CacheConfig(_Strict):
    dir: str | None = None  # fingerprint cache directory; off unless set here, by --cache-dir or DATAGATE_CACHE_DIR
    max_mb: float = 512
    enabled: bool = True  # --no-cache turns it off even when a directory is configured


class DataGateConfig(_Strict):
    preset: Literal["quick", "standard", "strict"] = "standard"
    fail_on: Severity | None = None
    seed: int = 0
    chunk_size: int = 4096
    workers: int | None = None
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    remote: RemoteConfig = Field(default_factory=RemoteConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    thresholds: dict[str, float] = Field(default_factory=dict)
    code: CodeConfig = Field(default_factory=CodeConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)

    @field_validator("fail_on", mode="before")
    @classmethod
    def _sev(cls, v: object) -> object:
        return Severity.parse(v) if isinstance(v, str) else v
