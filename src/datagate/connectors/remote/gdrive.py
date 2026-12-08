"""Google Drive connector: shared files (with the large-file confirm flow), folders and Sheets (CSV export).

Folder listing uses the Drive v3 API when GOOGLE_API_KEY is set, otherwise the public embedded folder
view. Everything is read-only; nothing is ever written to Drive.
"""

from __future__ import annotations

import html
import os
import re
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

import httpx

from datagate.config.loader import ResolvedConfig
from datagate.connectors.dataset import TreeDatasetAdapter
from datagate.connectors.filetree import RemoteEntry, RemoteTree, TreeInfo
from datagate.connectors.layout import file_format
from datagate.connectors.remote.budget import Budget, Staging
from datagate.connectors.remote.http_client import HttpClient, Peek
from datagate.connectors.remote.http_stream import filename_for, open_single_file
from datagate.connectors.remote.resolver import SourceSpec
from datagate.core.errors import (
    PrivateOrDeleted,
    RateLimited,
    RemoteAccessError,
    RemoteNotFound,
    UnsupportedSource,
)
from datagate.core.records import EventSink
from datagate.core.scrub import register_secret

FOLDER_MIME = "application/vnd.google-apps.folder"
MAX_DEPTH = 5
MAX_FILES = 10_000
SHARE_HINT = "open the sharing dialog and set General access to 'Anyone with the link' (Viewer)"

_FORM = re.compile(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"[^>]*>(.*?)</form>', re.S | re.I)
_INPUT = re.compile(r'<input[^>]*type="hidden"[^>]*name="([^"]+)"[^>]*value="([^"]*)"', re.I)
_CONFIRM_LINK = re.compile(r'href="([^"]*(?:uc|download)\?[^"]*confirm=[^"]+)"', re.I)
_QUOTA = re.compile(r"too many users have viewed or downloaded|download quota|quota exceeded", re.I)
_ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-([A-Za-z0-9_-]+)".*?<a href="([^"]+)".*?'
    r'<div class="flip-entry-title">([^<]*)</div>', re.S)


def usercontent_base() -> str:
    return os.environ.get("DATAGATE_GDRIVE_USERCONTENT", "https://drive.usercontent.google.com").rstrip("/")


def drive_web_base() -> str:
    return os.environ.get("DATAGATE_GDRIVE_WEB", "https://drive.google.com").rstrip("/")


def docs_base() -> str:
    return os.environ.get("DATAGATE_GDRIVE_DOCS", "https://docs.google.com").rstrip("/")


def drive_api_base() -> str:
    return os.environ.get("DATAGATE_GDRIVE_API", "https://www.googleapis.com/drive/v3").rstrip("/")


def google_api_key() -> str | None:
    key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if key:
        register_secret(key)
    return key or None


def _signin(url: str) -> bool:
    parts = urlsplit(url)
    return (parts.hostname or "").startswith("accounts.google.") or parts.path.rstrip("/").endswith(
        ("/ServiceLogin", "/signin/identifier", "/v3/signin"))


def classify_html(peek: Peek, what: str) -> str | None:
    """Return a confirm URL for the large-file interstitial, or raise a typed error for other pages."""
    if _signin(peek.final_url):
        raise PrivateOrDeleted(f"Google Drive {what} is not shared publicly (redirected to sign-in)", hint=SHARE_HINT)
    page = peek.html or ""
    if _QUOTA.search(page):
        raise RateLimited(f"Google Drive download quota exceeded for this {what}",
                          hint="Drive limits popular files; wait up to 24h or ask the owner for a copy")
    form = _FORM.search(page)
    if form:
        action = html.unescape(form.group(1))
        params = {k: html.unescape(v) for k, v in _INPUT.findall(form.group(2))}
        return urljoin(peek.final_url, action) + "?" + urlencode(params)
    link = _CONFIRM_LINK.search(page)
    if link:
        return urljoin(peek.final_url, html.unescape(link.group(1)))
    if peek.status == 404 or "not found" in page.lower() or "does not exist" in page.lower():
        raise RemoteNotFound(f"Google Drive {what} not found (deleted, or the link is wrong)")
    if "sign in" in page.lower() or "you need access" in page.lower():
        raise PrivateOrDeleted(f"Google Drive {what} needs permission to view", hint=SHARE_HINT)
    raise RemoteAccessError(f"Google Drive returned an unexpected page for this {what}",
                            hint="check the link opens in a private browser window")


def resolve_download(client: HttpClient, file_id: str, what: str = "file") -> Peek:
    """Turn a file id into a direct download (following the virus-scan confirm form when present)."""
    url = f"{usercontent_base()}/download?" + urlencode({"id": file_id, "export": "download"})
    for _ in range(3):
        peek = client.peek(url)
        if peek.html is None:
            if _signin(peek.final_url):
                raise PrivateOrDeleted(f"Google Drive {what} is not shared publicly", hint=SHARE_HINT)
            return peek
        url = classify_html(peek, what) or url
    raise RemoteAccessError(f"Google Drive kept returning a confirmation page for this {what}",
                            hint="download the file manually and audit the local copy")


def open_gdrive(spec: SourceSpec, cfg: ResolvedConfig, budget: Budget, events: EventSink, staging: Staging,
                client: HttpClient, split_filter: list[str] | None = None) -> Any:
    assert spec.file_id and spec.kind in ("file", "folder", "sheet")

    def hook(resp: httpx.Response, url: str) -> None:
        if resp.status_code in (401, 403):
            raise PrivateOrDeleted(f"Google Drive refused access (HTTP {resp.status_code})", hint=SHARE_HINT)
        if resp.status_code == 429:
            raise RateLimited("Google Drive rate limit reached (HTTP 429)", hint="wait and retry")

    client.error_hooks.append(hook)
    display = spec.display
    if spec.kind == "sheet":
        gid = spec.extra.get("gid", "0")
        url = f"{docs_base()}/spreadsheets/d/{spec.file_id}/export?" + urlencode({"format": "csv", "gid": gid})
        peek = client.peek(url)
        if peek.html is not None:
            classify_html(peek, "sheet")
        return open_single_file(client, cfg, budget, events, staging, split_filter, provider="gdrive",
                                display=display, url=peek.final_url, name=f"sheet-{gid}.csv", size=peek.size,
                                content_type="text/csv", accept_ranges=peek.accept_ranges)
    if spec.kind == "file":
        peek = resolve_download(client, spec.file_id)
        name = filename_for(peek.final_url, peek.content_disposition)
        if name in ("download", "uc"):
            name = f"{spec.file_id}.bin"
        return open_single_file(client, cfg, budget, events, staging, split_filter, provider="gdrive",
                                display=display, url=peek.final_url, name=name, size=peek.size,
                                content_type=peek.content_type, accept_ranges=peek.accept_ranges)

    key = google_api_key()
    notes: list[str] = []
    if key:
        files = _list_api(client, spec.file_id, key)
        notes.append("folder listed with the Drive v3 API (GOOGLE_API_KEY)")
    else:
        files = _list_embedded(client, spec.file_id)
        notes.append("folder listed from the public embedded folder view (set GOOGLE_API_KEY for sizes)")
    entries = [RemoteEntry(path, fid, size) for path, fid, size in files if file_format(path) is not None]
    if not entries:
        raise UnsupportedSource("no supported data files in this Google Drive folder",
                                hint="the folder must be shared as 'Anyone with the link' and contain data files")

    def resolve(entry: RemoteEntry) -> None:
        fid = entry.url
        if key:
            entry.url = f"{drive_api_base()}/files/{fid}?" + urlencode({"alt": "media", "key": key})
            return
        peek = resolve_download(client, fid, what=f"file '{entry.path}'")
        entry.url = peek.final_url
        entry.size = peek.size or entry.size

    total = sum(e.size or 0 for e in entries) or None
    info = TreeInfo(provider="gdrive", display=display, is_remote=True, total_bytes=total)
    adapter = TreeDatasetAdapter(RemoteTree(client, entries, staging, info, resolver=resolve), cfg, budget,
                                 events, staging, split_filter=split_filter)
    adapter.inferences.extend(notes)
    return adapter


def _list_api(client: HttpClient, folder_id: str, key: str) -> list[tuple[str, str, int | None]]:
    out: list[tuple[str, str, int | None]] = []
    stack: list[tuple[str, str, int]] = [(folder_id, "", 0)]
    while stack and len(out) < MAX_FILES:
        fid, prefix, depth = stack.pop()
        token: str | None = None
        for _ in range(1000):
            params: dict[str, Any] = {"q": f"'{fid}' in parents and trashed=false", "pageSize": 1000, "key": key,
                                      "fields": "nextPageToken,files(id,name,mimeType,size)"}
            if token:
                params["pageToken"] = token
            data, _ = client.get_json(f"{drive_api_base()}/files", params=params)
            for f in data.get("files", []) if isinstance(data, dict) else []:
                name = str(f.get("name", "")).replace("/", "_")
                if f.get("mimeType") == FOLDER_MIME:
                    if depth + 1 <= MAX_DEPTH:
                        stack.append((f["id"], f"{prefix}{name}/", depth + 1))
                else:
                    size = f.get("size")
                    out.append((prefix + name, f["id"], int(size) if size is not None else None))
            token = data.get("nextPageToken") if isinstance(data, dict) else None
            if not token:
                break
    return sorted(out)[:MAX_FILES]


def _list_embedded(client: HttpClient, folder_id: str) -> list[tuple[str, str, int | None]]:
    out: list[tuple[str, str, int | None]] = []
    stack: list[tuple[str, str, int]] = [(folder_id, "", 0)]
    seen: set[str] = set()
    while stack and len(out) < MAX_FILES:
        fid, prefix, depth = stack.pop()
        if fid in seen:
            continue
        seen.add(fid)
        resp = client.get_small(f"{drive_web_base()}/embeddedfolderview", params={"id": fid})
        if _signin(str(resp.request.url)):
            raise PrivateOrDeleted("Google Drive folder is not shared publicly (redirected to sign-in)",
                                   hint=SHARE_HINT)
        for entry_id, href, title in _ENTRY.findall(resp.text):
            name = html.unescape(title).strip().replace("/", "_")
            if "/folders/" in href:
                if depth + 1 <= MAX_DEPTH:
                    stack.append((entry_id, f"{prefix}{name}/", depth + 1))
            else:
                out.append((prefix + name, entry_id, None))
    return sorted(out)[:MAX_FILES]
