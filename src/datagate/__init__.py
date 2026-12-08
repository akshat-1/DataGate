"""DataGate: local-first, zero-GPU pre-flight auditor for ML datasets and data pipelines."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0.dev0"

__all__ = ["__version__", "probe_loaders"]


def probe_loaders(train: Any = None, val: Any = None, test: Any = None, *, batches: int = 10,
                  loaders: dict[str, Any] | None = None) -> Any:
    """Check live DataLoaders in-process (notebooks): returns an AuditReport with PROBE_* findings."""
    from datagate.checks.loader_probe import probe_loaders as _probe

    return _probe(train, val, test, batches=batches, loaders=loaders)
