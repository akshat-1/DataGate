"""Shared test configuration: offline, CPU-only, deterministic, and no leaked temp dirs."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.mock_http import MockServer

os.environ["CUDA_VISIBLE_DEVICES"] = ""


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")  # 2026-01-01T00:00:00Z
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "KAGGLE_USERNAME", "KAGGLE_KEY",
                "GOOGLE_API_KEY", "DATAGATE_HF_DATASETS_SERVER", "DATAGATE_KAGGLE_API", "DATAGATE_GDRIVE_USERCONTENT",
                "DATAGATE_GDRIVE_WEB", "DATAGATE_GDRIVE_DOCS", "DATAGATE_GDRIVE_API", "DATAGATE_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path_factory.mktemp("hf_home")))
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path_factory.mktemp("kaggle")))


@pytest.fixture(autouse=True)
def retry_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """HTTP retry backoff never really sleeps in tests; the requested waits are recorded instead."""
    from datagate.connectors.remote import http_client

    waits: list[float] = []
    monkeypatch.setattr(http_client, "_sleep", waits.append)
    return waits


def _datagate_dirs() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob(f"datagate-{os.getpid()}-*")}


@pytest.fixture(autouse=True)
def _no_temp_leaks() -> Iterator[None]:
    before = _datagate_dirs()
    yield
    leaked = _datagate_dirs() - before
    assert not leaked, f"temporary staging dirs leaked: {sorted(leaked)}"


@pytest.fixture
def server() -> Iterator[MockServer]:
    srv = MockServer().start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def cfg_factory():
    from datagate.config.loader import resolve_config

    def make(**overrides):
        return resolve_config(None, overrides or None, cwd=Path(tempfile.gettempdir()) / "nonexistent-cwd")

    return make
