"""Hugging Face Hub emulator mounted on the MockServer (API listing + resolve redirects to a 'CDN')."""

from __future__ import annotations

import json
from typing import Any

from datagate.testing.mock_http import MockServer, Route


def mount_hf_dataset(server: MockServer, repo: str, files: dict[str, bytes], *, gated: bool = False,
                     page_size: int | None = None, range_ok: bool = True) -> None:
    server.add(f"/api/datasets/{repo}", json.dumps({"id": repo, "gated": "manual" if gated else False}).encode(),
               content_type="application/json")
    listing = [{"type": "file", "path": p, "size": len(b)} for p, b in sorted(files.items())]
    listing.insert(0, {"type": "directory", "path": "data", "size": 0})
    listing.append({"type": "file", "path": "README.md", "size": 10})

    def tree(query: dict[str, list[str]]) -> tuple[int, bytes, dict[str, str]]:
        if page_size is None:
            return 200, json.dumps(listing).encode(), {"Content-Type": "application/json"}
        page = int(query.get("cursor", ["0"])[0])
        chunk = listing[page * page_size:(page + 1) * page_size]
        headers: dict[str, Any] = {"Content-Type": "application/json"}
        if (page + 1) * page_size < len(listing):
            headers["Link"] = f'<{server.base}/api/datasets/{repo}/tree/main?cursor={page + 1}>; rel="next"'
        return 200, json.dumps(chunk).encode(), headers

    server.routes[f"/api/datasets/{repo}/tree/main"] = Route(handler=tree)
    for path, body in files.items():
        cdn = f"/cdn/{repo}/{path}"
        if gated:
            server.add(f"/datasets/{repo}/resolve/main/{path}", b"gated", status=401, content_type="text/plain")
        else:
            server.add(f"/datasets/{repo}/resolve/main/{path}", redirect=server.url(cdn))
        server.add(cdn, body, range_ok=range_ok)


# ---- Kaggle -------------------------------------------------------------------------------------
def mount_kaggle(server: MockServer, storage: MockServer, *, owner: str = "alice", slug: str = "ds",
                 files: dict[str, bytes], competition: str | None = None, rules_accepted: bool = True,
                 page_size: int | None = None, zipped: set[str] | None = None) -> str:
    """Kaggle API v1 on `server`; downloads redirect to signed URLs on a separate `storage` host."""
    listing = [{"name": n, "totalBytes": len(b)} for n, b in sorted(files.items())]
    if competition:
        list_path = f"/api/v1/competitions/data/list/{competition}"
        dl_prefix = f"/api/v1/competitions/data/download/{competition}/"
    else:
        list_path = f"/api/v1/datasets/list/{owner}/{slug}"
        dl_prefix = f"/api/v1/datasets/download/{owner}/{slug}/"

    def list_handler(query: dict[str, list[str]]) -> tuple[int, bytes, dict[str, str]]:
        if competition and not rules_accepted:
            return 403, b'{"message": "You must accept this competition\'s rules"}', {"Content-Type": "application/json"}
        if page_size is None:
            body: Any = listing if competition else {"datasetFiles": listing, "nextPageToken": ""}
        else:
            page = int(query.get("pageToken", ["0"])[0])
            chunk = listing[page * page_size:(page + 1) * page_size]
            more = (page + 1) * page_size < len(listing)
            body = {"datasetFiles": chunk, "nextPageToken": str(page + 1) if more else ""}
        return 200, json.dumps(body).encode(), {"Content-Type": "application/json"}

    server.routes[list_path] = Route(handler=list_handler)
    for name, body in files.items():
        signed = f"/signed/{owner}/{slug}/{name}"
        headers = {}
        if zipped and name in zipped:
            import io
            import zipfile

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(name, body)
            body = buf.getvalue()
            headers["Content-Disposition"] = f'attachment; filename="{name}.zip"'
        storage.add(signed, body, headers=headers)
        if competition and not rules_accepted:
            server.add(dl_prefix + name, b"forbidden", status=403, content_type="text/plain")
        else:
            server.add(dl_prefix + name, redirect=storage.url(signed + "?X-Goog-Signature=sig123secret"))
    return server.url("/api/v1")


# ---- Google Drive ---------------------------------------------------------------------------------
CONFIRM_PAGE = """<!DOCTYPE html><html><head><title>Google Drive - Virus scan warning</title></head><body>
<p>Google Drive can't scan this file for viruses.</p>
<form id="download-form" action="{action}" method="get">
<input type="hidden" name="id" value="{fid}"><input type="hidden" name="export" value="download">
<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="u-123">
<input type="submit" value="Download anyway"></form></body></html>"""
QUOTA_PAGE = ("<html><body><p>Sorry, you can't view or download this file at this time.</p><p>Too many users have "
              "viewed or downloaded this file recently.</p></body></html>")


def mount_gdrive_file(server: MockServer, fid: str, name: str, body: bytes, *, large: bool = False,
                      mode: str = "ok") -> None:
    """usercontent `/download?id=` endpoint: direct file, confirm interstitial, quota page or sign-in."""
    content = f"/content/{fid}"
    server.add(content, body, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    def handler(query: dict[str, list[str]]) -> tuple[int, bytes, dict[str, str]]:
        if query.get("id", [""])[0] != fid:
            return 404, b"<html>File not found</html>", {"Content-Type": "text/html"}
        if mode == "quota":
            return 200, QUOTA_PAGE.encode(), {"Content-Type": "text/html; charset=utf-8"}
        if mode == "private":
            return 302, b"", {"Location": server.url("/v3/signin/identifier?continue=x")}
        if large and query.get("confirm", [""])[0] != "t":
            page = CONFIRM_PAGE.format(action=server.url("/download"), fid=fid)
            return 200, page.encode(), {"Content-Type": "text/html; charset=utf-8"}
        return 302, b"", {"Location": server.url(content)}

    server.routes["/download"] = Route(handler=handler)
    server.add("/v3/signin/identifier", b"<html>Sign in</html>", content_type="text/html")


def mount_gdrive_folder(server: MockServer, folder_id: str, tree: dict[str, bytes], *, api_key: str | None = None) -> None:
    """Public folder tree served both as embeddedfolderview HTML and as the Drive v3 files API."""
    folders: dict[str, dict[str, str]] = {"": {}}  # folder path -> {child name: id}
    ids: dict[str, str] = {"": folder_id}
    blobs: dict[str, bytes] = {}
    for path, body in sorted(tree.items()):
        parts = path.split("/")
        for depth in range(1, len(parts)):
            sub = "/".join(parts[:depth])
            if sub not in ids:
                ids[sub] = f"fold{len(ids):04d}xxxxxxx"
                folders.setdefault("/".join(parts[:depth - 1]), {})[parts[depth - 1]] = ids[sub]
                folders.setdefault(sub, {})
        fid = f"file{len(blobs):04d}xxxxxxx"
        blobs[fid] = body
        folders.setdefault("/".join(parts[:-1]), {})[parts[-1]] = fid
    by_id = {v: k for k, v in ids.items()}

    def embedded(query: dict[str, list[str]]) -> tuple[int, bytes, dict[str, str]]:
        path = by_id.get(query.get("id", [""])[0])
        if path is None:
            return 404, b"<html>not found</html>", {"Content-Type": "text/html"}
        rows = []
        for name, cid in sorted(folders[path].items()):
            href = (f"https://drive.google.com/drive/folders/{cid}" if cid in by_id
                    else f"https://drive.google.com/file/d/{cid}/view?usp=drive_web")
            rows.append(f'<div class="flip-entry" id="entry-{cid}" tabindex="0"><div class="flip-entry-info">'
                        f'<a href="{href}" target="_blank"><div class="flip-entry-title">{name}</div></a></div></div>')
        return 200, ("<html><body>" + "".join(rows) + "</body></html>").encode(), {"Content-Type": "text/html"}

    server.routes["/embeddedfolderview"] = Route(handler=embedded)

    def api_list(query: dict[str, list[str]]) -> tuple[int, bytes, dict[str, str]]:
        if api_key is not None and query.get("key", [""])[0] != api_key:
            return 403, b'{"error": "bad key"}', {"Content-Type": "application/json"}
        q = query.get("q", [""])[0]
        parent = q.split("'")[1]
        path = by_id[parent]
        files = []
        for name, cid in sorted(folders[path].items()):
            if cid in by_id:
                files.append({"id": cid, "name": name, "mimeType": "application/vnd.google-apps.folder"})
            else:
                files.append({"id": cid, "name": name, "mimeType": "text/plain", "size": str(len(blobs[cid]))})
        return 200, json.dumps({"files": files}).encode(), {"Content-Type": "application/json"}

    server.routes["/drive/v3/files"] = Route(handler=api_list)
    for fid, body in blobs.items():
        server.add(f"/drive/v3/files/{fid}", body)  # alt=media
    server.routes["/download"] = Route(handler=lambda q: (302, b"", {"Location": server.url(f"/content/{q['id'][0]}")}))
    for fid, body in blobs.items():
        server.add(f"/content/{fid}", body)
