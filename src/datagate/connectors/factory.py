"""Open the right dataset adapter for a resolved source."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TarStreamAdapter, TreeDatasetAdapter
from datagate.connectors.filetree import LocalTree, TarIndexTooLarge, TarIndexTree, TreeInfo, ZipTree
from datagate.connectors.layout import file_format
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import DatasetLayoutError, UnsupportedSource
from datagate.core.records import EventSink


def open_source(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
                client: HttpClient | None, split_filter: list[str] | None = None) -> Any:
    if spec.provider == "local":
        assert spec.path is not None
        path = Path(spec.path).expanduser()
        if not path.exists():
            raise DatasetLayoutError(f"dataset path not found: {spec.path}")
        fmt = file_format(path.name) if path.is_file() else None
        info = TreeInfo(provider="local", display=str(path), is_remote=False)
        if fmt == "zip":
            return TreeDatasetAdapter(ZipTree(open(path, "rb"), budget, info), cfg, budget, events, staging,
                                      split_filter=split_filter)
        if fmt == "tar" and path.name.lower().endswith(".tar"):
            fh = open(path, "rb")  # noqa: SIM115 - owned by the tree, closed by the adapter
            try:
                tree = TarIndexTree(fh, budget, info)
            except TarIndexTooLarge:
                fh.close()
            else:
                return TreeDatasetAdapter(tree, cfg, budget, events, staging, split_filter=split_filter)
        if fmt == "tar":
            return TarStreamAdapter(lambda: open(path, "rb"), "", cfg, budget, events, staging, info,
                                    split_filter=split_filter)
        return TreeDatasetAdapter(LocalTree(path), cfg, budget, events, staging, split_filter=split_filter)

    if client is None:  # pragma: no cover - engine always supplies a client for remote specs
        raise AssertionError("remote source without HTTP client")
    if spec.provider == "http":
        from datagate.connectors.remote.http_stream import open_http

        return open_http(spec, cfg, budget, events, staging, client, split_filter)
    if spec.provider == "huggingface":
        from datagate.connectors.remote.huggingface import open_huggingface

        return open_huggingface(spec, cfg, budget, events, staging, client, split_filter)
    if spec.provider == "kaggle":
        from datagate.connectors.remote.kaggle import open_kaggle

        return open_kaggle(spec, cfg, budget, events, staging, client, split_filter)
    if spec.provider == "gdrive":
        from datagate.connectors.remote.gdrive import open_gdrive

        return open_gdrive(spec, cfg, budget, events, staging, client, split_filter)
    if spec.provider == "cloud":
        from datagate.connectors.remote.cloud_store import open_cloud

        return open_cloud(spec, cfg, budget, events, staging, split_filter)
    raise UnsupportedSource(f"unsupported source provider {spec.provider}")
