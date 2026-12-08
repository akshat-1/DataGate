"""Preset tables: quick / standard / strict. Every numeric threshold lives here."""

from __future__ import annotations

from typing import Any

from datagate.core.models import Severity

CHECK_GROUPS = ("integrity", "schema", "exact_dups", "near_dups", "temporal_group", "distribution",
                "code_static", "probe", "semantic")

BASE_THRESHOLDS: dict[str, float] = {
    "extreme_aspect_ratio": 5.0,
    "tiny_image_px": 16,
    "max_image_pixels": 178_956_970,  # Pillow's default bomb limit x2
    "missing_label_high_ratio": 0.01,
    "max_distinct_tracked": 10_000,
    "mixed_mode_min_minority": 1,
    "probe_batches": 10,
    # leakage
    "near_dup_image_hamming": 6,
    "near_dup_text_jaccard": 0.8,
    "text_min_chars": 40,
    "short_text_chars": 20,
    "short_text_tokens": 4,
    "float_decimals": 6,
    "hot_bucket_limit": 1000,
    "temporal_high_ratio": 0.01,
    "temporal_min_parse_ratio": 0.95,
    "group_critical_ratio": 0.10,
    # distribution
    "imbalance_ratio": 20,
    "label_shift_warn": 0.15,
    "label_shift_high": 0.30,
    "min_eval_for_shift": 30,
    "shortcut_purity": 0.95,
    "shortcut_coverage": 0.8,
    "shortcut_min_support": 20,
    "shortcut_cramers_v_high": 0.5,
    "shortcut_min_samples": 50,
    # semantic (Phase 4, opt-in); cosine thresholds are for the default FastEmbed models
    "semantic_text_cosine": 0.92,
    "semantic_image_cosine": 0.93,
    "semantic_min_tokens": 5,
    "outlier_k": 10,
    "outlier_iqr_k": 3.0,
    "outlier_warn_ratio": 0.05,
    "cluster_shift_ratio": 5.0,
    "cluster_min_support": 20,
    "covariate_auc_warn": 0.75,
    "covariate_auc_high": 0.85,
    "shift_min_samples": 50,
    "label_noise_min_class": 5,
    "label_noise_max_samples": 10_000,
    "label_noise_warn_ratio": 0.02,
    "label_noise_max_suspects": 200,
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
        "thresholds": {"extreme_aspect_ratio": 4.0, "probe_batches": 20, "near_dup_image_hamming": 8,
                       "near_dup_text_jaccard": 0.7, "imbalance_ratio": 10, "shortcut_purity": 0.90},
    },
}


def preset_thresholds(name: str) -> dict[str, float]:
    merged = dict(BASE_THRESHOLDS)
    merged.update(PRESETS[name]["thresholds"])
    return merged
