"""Hugging Face Hub emulator mounted on the MockServer (API listing + resolve redirects to a 'CDN')."""

from __future__ import annotations

import json
from typing import Any

from tests.support.mock_http import MockServer, Route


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
