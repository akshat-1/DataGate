"""Hugging Face Hub dataset connector over the public REST API (no huggingface_hub dependency).

Order: repo info -> recursive file tree (paths + sizes) -> data files mapped to splits -> Parquet
range reads / JSONL & CSV streams. Script-only repos fall back to the datasets-server Parquet export.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TreeDatasetAdapter
from datagate.connectors.filetree import RemoteEntry, RemoteTree, TreeInfo
from datagate.connectors.layout import file_format
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import AuthRequired, GatedRepo, RemoteNotFound, UnsupportedSource
from datagate.core.records import EventSink
from datagate.core.scrub import register_secret

_LINK_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')


def hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def datasets_server() -> str:
    return os.environ.get("DATAGATE_HF_DATASETS_SERVER", "https://datasets-server.huggingface.co").rstrip("/")


def hf_token() -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            token = os.environ[var].strip()
            register_secret(token)
            return token
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token"))
    try:
        token = token_file.read_text().strip()
    except OSError:
        return None
    register_secret(token)
    return token or None


def open_huggingface(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink,
                     staging: Staging, client: HttpClient, split_filter: list[str] | None = None) -> TreeDatasetAdapter:
    assert spec.repo
    ep = hf_endpoint()
    repo, rev = spec.repo, spec.revision or "main"
    token = hf_token()
    if token:
        for host in {urlsplit(ep).hostname or "", "huggingface.co", "hf.co"}:
            client.add_auth(host, {"Authorization": f"Bearer {token}"})
    page = f"https://huggingface.co/datasets/{repo}"

    def hook(resp: httpx.Response, url: str) -> None:
        if resp.status_code in (401, 403):
            if token:
                raise GatedRepo(f"access to Hugging Face dataset '{repo}' was refused (HTTP {resp.status_code})",
                                hint=f"accept the dataset terms at {page} with the account that owns HF_TOKEN")
            raise GatedRepo(f"Hugging Face dataset '{repo}' is gated or private (HTTP {resp.status_code})",
                            hint=f"accept the terms at {page}, then `export HF_TOKEN=<read token>` and retry")
        if resp.status_code == 404:
            raise RemoteNotFound(f"Hugging Face dataset '{repo}' (revision '{rev}') not found",
                                 hint="check the name/revision; private repos also need HF_TOKEN")

    client.error_hooks.append(hook)
    api_info = f"{ep}/api/datasets/{repo}" + (f"/revision/{quote(rev, safe='')}" if rev != "main" else "")
    info, _ = client.get_json(api_info)
    gated = bool(info.get("gated")) if isinstance(info, dict) else False

    files = _list_tree(client, f"{ep}/api/datasets/{repo}/tree/{quote(rev, safe='')}")
    entries: list[RemoteEntry] = []
    for f in files:
        path = f.get("path", "")
        if spec.subpath and not (path == spec.subpath or path.startswith(spec.subpath.rstrip("/") + "/")):
            continue
        if cfg.raw.remote.files and not any(fnmatch.fnmatch(path, pat) or fnmatch.fnmatch(Path(path).name, pat)
                                            for pat in cfg.raw.remote.files):
            continue
        if file_format(path) is None:
            continue
        url = f"{ep}/datasets/{repo}/resolve/{quote(rev, safe='')}/{quote(path)}"
        lfs = f.get("lfs")
        oid = (lfs.get("oid") if isinstance(lfs, dict) else None) or f.get("oid")
        entries.append(RemoteEntry(path, url, f.get("size"), version=f"oid={oid}" if oid else None))

    notes: list[str] = []
    if not entries:
        entries = _parquet_export(client, repo, notes)
    if not entries:
        raise UnsupportedSource(f"no supported data files found in Hugging Face dataset '{repo}'",
                                hint="use --remote-files to pick files, or check the dataset has data files")
    total = sum(e.size or 0 for e in entries) or None
    tree_info = TreeInfo(provider="huggingface", display=f"hf://datasets/{repo}@{rev}", is_remote=True,
                         total_bytes=total)
    adapter = TreeDatasetAdapter(RemoteTree(client, entries, staging, tree_info), cfg, budget, events, staging,
                                 split_filter=split_filter)
    adapter.inferences.extend(notes)
    if gated and not token:
        adapter.inferences.append("dataset is gated: file downloads need HF_TOKEN after accepting its terms")
    return adapter


def _list_tree(client: HttpClient, url: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    next_url: str | None = url
    params: dict[str, Any] | None = {"recursive": "true", "expand": "false"}
    for _ in range(1000):
        if next_url is None:
            break
        data, resp = client.get_json(next_url, params=params)
        params = None
        if isinstance(data, list):
            out.extend(d for d in data if isinstance(d, dict) and d.get("type") == "file")
        m = _LINK_NEXT.search(resp.headers.get("link", ""))
        next_url = m.group(1) if m else None
    return out


def _parquet_export(client: HttpClient, repo: str, notes: list[str]) -> list[RemoteEntry]:
    try:
        data, _ = client.get_json(f"{datasets_server()}/parquet", params={"dataset": repo})
    except (RemoteNotFound, AuthRequired, GatedRepo):
        return []
    files = data.get("parquet_files", []) if isinstance(data, dict) else []
    if not files:
        return []
    configs = sorted({f.get("config", "default") for f in files})
    config = "default" if "default" in configs else configs[0]
    notes.append(f"no raw data files: using the datasets-server Parquet export (config '{config}')")
    out = []
    for f in files:
        if f.get("config") != config:
            continue
        path = f"{config}/{f.get('split', 'train')}/{f.get('filename', 'data.parquet')}"
        out.append(RemoteEntry(path, f["url"], f.get("size")))
    return out
