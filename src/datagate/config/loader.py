"""Config resolution: CLI overrides > --config / .datagate.yaml > preset defaults."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from datagate.config.presets import BASE_THRESHOLDS, PRESETS, preset_thresholds
from datagate.config.schema import DataGateConfig
from datagate.core.errors import ConfigError
from datagate.core.models import Severity
from datagate.core.rules import RULES

DEFAULT_CONFIG_NAME = ".datagate.yaml"
_SECRET_KEY = re.compile(r"(?i)(token|secret|password|passwd|api[_-]?key|credential)")


@dataclass
class ResolvedConfig:
    raw: DataGateConfig
    preset: str
    fail_on: Severity
    thresholds: dict[str, float]
    checks: set[str]
    max_samples: int | None
    max_download_bytes: int | None
    remote_mode: str
    explicit_max_samples: int | None = None
    source_path: str | None = None
    notes: list[str] = field(default_factory=list)

    def threshold(self, key: str) -> float:
        return self.thresholds[key]

    def enabled(self, group: str) -> bool:
        return group in self.checks


def _reject_secret_keys(node: Any, path: str = "") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and _SECRET_KEY.search(key):
                raise ConfigError(
                    f"config key '{path}{key}' looks like a credential; DataGate never reads secrets from config",
                    hint="use the standard environment variable instead (e.g. HF_TOKEN, KAGGLE_KEY)",
                )
            _reject_secret_keys(value, f"{path}{key}.")
    elif isinstance(node, list):
        for item in node:
            _reject_secret_keys(item, path)


def load_config_file(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config {path} must be a YAML mapping")
    _reject_secret_keys(data)
    return data


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict):
            base_val = out.get(key)
            merged = _deep_merge(base_val if isinstance(base_val, dict) else {}, value)
            if merged or isinstance(base_val, dict):
                out[key] = merged
        elif value is not None:
            out[key] = value
    return out


def resolve_config(config_path: str | None = None, overrides: dict[str, Any] | None = None,
                   cwd: Path | None = None) -> ResolvedConfig:
    data: dict[str, Any] = {}
    source: str | None = None
    if config_path:
        p = Path(config_path)
        if not p.is_file():
            raise ConfigError(f"config file not found: {config_path}")
        data, source = load_config_file(p), str(p)
    else:
        candidate = (cwd or Path(os.getcwd())) / DEFAULT_CONFIG_NAME
        if candidate.is_file():
            data, source = load_config_file(candidate), str(candidate)
    if overrides:
        _reject_secret_keys(overrides)
        data = _deep_merge(data, overrides)
    try:
        cfg = DataGateConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {exc.errors(include_url=False)}") from exc

    preset = PRESETS[cfg.preset]
    thresholds = preset_thresholds(cfg.preset)
    unknown = set(cfg.thresholds) - set(BASE_THRESHOLDS)
    if unknown:
        raise ConfigError(f"unknown threshold keys: {sorted(unknown)}", hint=f"known: {sorted(BASE_THRESHOLDS)}")
    thresholds.update(cfg.thresholds)
    bad_rules = (set(cfg.checks.disable) | set(cfg.checks.severity_overrides)) - set(RULES)
    if bad_rules:
        raise ConfigError(f"unknown rule codes in checks: {sorted(bad_rules)}")

    mode = cfg.remote.mode
    if mode == "full-stream":
        max_samples, max_bytes = cfg.remote.max_samples, (
            int(cfg.remote.max_download_mb * 1024 * 1024) if cfg.remote.max_download_mb else None)
    else:
        max_samples = cfg.remote.max_samples or preset["remote"]["max_samples"]
        mb = cfg.remote.max_download_mb or preset["remote"]["max_download_mb"]
        max_bytes = int(mb * 1024 * 1024)
    return ResolvedConfig(
        raw=cfg,
        preset=cfg.preset,
        fail_on=cfg.fail_on or preset["fail_on"],
        thresholds=thresholds,
        checks=set(preset["checks"]) | ({"semantic"} if cfg.semantic.enabled or cfg.semantic.label_noise
                                        or cfg.semantic.embeddings else set()),
        max_samples=max_samples,
        max_download_bytes=max_bytes,
        remote_mode=mode,
        explicit_max_samples=cfg.remote.max_samples,
        source_path=source,
    )
