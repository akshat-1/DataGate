"""Preset tables: quick / standard / strict. Every numeric threshold lives here."""

from __future__ import annotations

from typing import Any

from datagate.core.models import Severity

CHECK_GROUPS = ("integrity", "schema", "exact_dups", "near_dups", "temporal_group", "distribution",
                "code_static", "probe")

BASE_THRESHOLDS: dict[str, float] = {
    "extreme_aspect_ratio": 5.0,
    "tiny_image_px": 16,
    "max_image_pixels": 178_956_970,  # Pillow's default bomb limit x2
    "missing_label_high_ratio": 0.01,
    "max_distinct_tracked": 10_000,
    "mixed_mode_min_minority": 1,
    "probe_batches": 10,
}

PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "checks": {"integrity", "schema", "exact_dups", "code_static", "probe"},
        "fail_on": Severity.CRITICAL,
        "remote": {"max_samples": 5_000, "max_download_mb": 100},
        "thresholds": {"probe_batches": 5},
    },
    "standard": {
        "checks": {"integrity", "schema", "exact_dups", "near_dups", "temporal_group", "distribution",
                   "code_static", "probe"},
        "fail_on": Severity.CRITICAL,
        "remote": {"max_samples": 20_000, "max_download_mb": 500},
        "thresholds": {"probe_batches": 10},
    },
    "strict": {
        "checks": {"integrity", "schema", "exact_dups", "near_dups", "temporal_group", "distribution",
                   "code_static", "probe"},
        "fail_on": Severity.HIGH,
        "remote": {"max_samples": 20_000, "max_download_mb": 500},
        "thresholds": {"extreme_aspect_ratio": 4.0, "probe_batches": 20},
    },
}


def preset_thresholds(name: str) -> dict[str, float]:
    merged = dict(BASE_THRESHOLDS)
    merged.update(PRESETS[name]["thresholds"])
    return merged
