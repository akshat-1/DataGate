"""Kaggle connector (datasets and competitions) over the public REST API v1 — no `kaggle` package.

Auth is HTTP Basic from KAGGLE_USERNAME/KAGGLE_KEY or kaggle.json and is sent only to the API host;
download endpoints redirect to signed storage URLs, which are fetched without credentials.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TreeDatasetAdapter
from datagate.connectors.filetree import RemoteEntry, RemoteTree, TreeInfo
from datagate.connectors.layout import file_format
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.http_client import HttpClient
from datagate.connectors.remote.http_stream import filename_for, open_single_file
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import (
    AuthRequired,
    PrivateOrDeleted,
    RateLimited,
    RemoteNotFound,
    RulesNotAccepted,
    UnsupportedSource,
)
from datagate.core.records import EventSink
from datagate.core.scrub import register_secret

# Endpoint paths in one table: Kaggle's API evolves, and the opt-in live smoke test watches for drift.
ENDPOINTS = {
    "dataset_list": "/datasets/list/{owner}/{slug}",
    "dataset_download": "/datasets/download/{owner}/{slug}/{file}",
    "competition_list": "/competitions/data/list/{name}",
    "competition_download": "/competitions/data/download/{name}/{file}",
}
EAGER_RESOLVE_MAX = 64
SETUP_HINT = ("create an API token at https://www.kaggle.com/settings (\"Create New Token\"), save it as "
              "~/.kaggle/kaggle.json with `chmod 600`, or export KAGGLE_USERNAME and KAGGLE_KEY")


def kaggle_api() -> str:
    return os.environ.get("DATAGATE_KAGGLE_API", "https://www.kaggle.com/api/v1").rstrip("/")


def kaggle_config_path() -> Path:
    base = os.environ.get("KAGGLE_CONFIG_DIR")
    return (Path(base) if base else Path.home() / ".kaggle") / "kaggle.json"


def kaggle_credentials() -> tuple[str, str] | None:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (user and key):
        try:
            data = json.loads(kaggle_config_path().read_text())
            user, key = data.get("username"), data.get("key")
        except (OSError, ValueError, AttributeError):
            return None
    if not (user and key):
        return None
    register_secret(str(key))
    token = base64.b64encode(f"{user}:{key}".encode()).decode("ascii")
    register_secret(token)
    return str(user), str(key)


def open_kaggle(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
                client: HttpClient, split_filter: list[str] | None = None) -> Any:
    assert spec.repo and spec.kind in ("dataset", "competition")
    version = spec.extra.get("version")
    creds = kaggle_credentials()
    if creds is None:
        raise AuthRequired("Kaggle downloads need API credentials, and none were found", hint=SETUP_HINT)
    api = kaggle_api()
    api_host = (urlsplit(api).hostname or "www.kaggle.com").lower()
    basic = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode("ascii")
    client.add_auth(api_host, {"Authorization": f"Basic {basic}"})
    competition = spec.kind == "competition"
    page = (f"https://www.kaggle.com/competitions/{spec.repo}" if competition
            else f"https://www.kaggle.com/datasets/{spec.repo}")

    def hook(resp: httpx.Response, url: str) -> None:
        if (urlsplit(url).hostname or "").lower() != api_host:
            return  # signed storage URLs: generic handling
        code = resp.status_code
        if code == 401:
            raise AuthRequired("Kaggle rejected the API credentials (HTTP 401)", hint=SETUP_HINT)
        if code == 403 and competition:
            raise RulesNotAccepted(f"the rules of Kaggle competition '{spec.repo}' have not been accepted (HTTP 403)",
                                   hint=f"accept the rules at {page}/rules with the account in kaggle.json")
        if code == 403:
            raise PrivateOrDeleted(f"Kaggle dataset '{spec.repo}' is private or you lack access (HTTP 403)",
                                   hint=f"check {page} is visible to the account in kaggle.json")
        if code == 404:
            raise RemoteNotFound(f"Kaggle {spec.kind} '{spec.repo}' not found (HTTP 404)",
                                 hint=f"check the URL ({page})")
        if code == 429:
            raise RateLimited("Kaggle API rate limit reached (HTTP 429)", hint="wait a minute and retry")

    client.error_hooks.append(hook)
    files = _list_files(client, api, spec)
    notes = [f"Kaggle {spec.kind} '{spec.repo}': {len(files)} files listed"]
    picked = _select(files, cfg.raw.remote.files)
    if not picked:
        raise UnsupportedSource(f"no supported data files in Kaggle {spec.kind} '{spec.repo}'",
                                hint="use --remote-files to choose files (e.g. --remote-files 'train*.csv')")

    def download_url(name: str) -> str:
        if competition:
            path = ENDPOINTS["competition_download"].format(name=spec.repo, file=quote(name))
        else:
            owner, slug = spec.repo.split("/", 1)  # type: ignore[union-attr]
            path = ENDPOINTS["dataset_download"].format(owner=owner, slug=slug, file=quote(name))
        query = f"?datasetVersionNumber={version}" if version and not competition else ""
        return f"{api}{path}{query}"

    display = page + (f"/versions/{version}" if version else "")
    if len(picked) == 1 and file_format(picked[0][0]) in ("zip", "tar"):
        name, size = picked[0]
        peek = client.peek(download_url(name))
        return open_single_file(client, cfg, budget, events, staging, split_filter, provider="kaggle",
                                display=display, url=peek.final_url, name=name, size=peek.size or size,
                                content_type=peek.content_type, accept_ranges=peek.accept_ranges)

    def resolve(entry: RemoteEntry) -> None:
        """Follow the API redirect once; Range reads then go straight to the signed storage URL."""
        peek = client.peek(entry.url)
        entry.url = peek.final_url
        entry.size = peek.size or entry.size
        served = filename_for(peek.final_url, peek.content_disposition)
        if served.lower().endswith(".zip") and file_format(entry.path) != "zip":
            entry.path = f"{entry.path}.zip"  # large files are served zipped: read them as archives

    entries = [RemoteEntry(name, download_url(name), size) for name, size in picked]
    lazy = len(entries) > EAGER_RESOLVE_MAX
    if not lazy:  # headers only: learn signed URLs, real sizes and zipped-on-serve files before planning
        for e in entries:
            resolve(e)
    else:
        notes.append(f"{len(entries)} files: download URLs are resolved lazily (zipped-on-serve files are skipped)")
    total = sum(e.size or 0 for e in entries) or None
    info = TreeInfo(provider="kaggle", display=display, is_remote=True, total_bytes=total)
    tree = RemoteTree(client, entries, staging, info, resolver=_lazy(resolve) if lazy else None)
    adapter = TreeDatasetAdapter(tree, cfg, budget, events, staging, split_filter=split_filter)
    adapter.inferences.extend(notes)
    return adapter


def _lazy(resolve: Any) -> Any:
    def run(entry: RemoteEntry) -> None:
        original = entry.path
        resolve(entry)
        if entry.path != original:
            raise UnsupportedSource(f"Kaggle serves '{original}' only as a zip archive",
                                    hint=f"use --remote-files '{original}' to audit it on its own")
    return run


def _list_files(client: HttpClient, api: str, spec: SourceSpec) -> list[tuple[str, int | None]]:
    assert spec.repo
    version = spec.extra.get("version")
    if spec.kind == "competition":
        url = api + ENDPOINTS["competition_list"].format(name=spec.repo)
    else:
        owner, slug = spec.repo.split("/", 1)
        url = api + ENDPOINTS["dataset_list"].format(owner=owner, slug=slug)
    out: list[tuple[str, int | None]] = []
    token: str | None = None
    for _ in range(200):
        params: dict[str, Any] = {}
        if token:
            params["pageToken"] = token
        if version and spec.kind == "dataset":
            params["datasetVersionNumber"] = version
        data, _resp = client.get_json(url, params=params or None)
        if isinstance(data, list):
            items, token = data, None
        elif isinstance(data, dict):
            if data.get("errorMessage"):
                raise RemoteNotFound(f"Kaggle: {data['errorMessage']}")
            items = data.get("datasetFiles") or data.get("files") or []
            token = data.get("nextPageToken") or None
        else:
            items, token = [], None
        for it in items:
            if not isinstance(it, dict):
                continue
            name = it.get("name") or it.get("ref")
            size = it.get("totalBytes", it.get("size"))
            if name:
                out.append((str(name), int(size) if isinstance(size, (int, float)) else None))
        if not token:
            break
    return out


def _select(files: list[tuple[str, int | None]], patterns: list[str]) -> list[tuple[str, int | None]]:
    picked = []
    for name, size in files:
        if patterns and not any(fnmatch.fnmatch(name, p) or fnmatch.fnmatch(PurePosixPath(name).name, p)
                                for p in patterns):
            continue
        if file_format(name) is None:
            continue
        picked.append((name, size))
    return sorted(picked)
