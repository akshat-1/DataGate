"""`datagate view`: a local triage UI for an audit report.

Security model (the viewer may sit next to private data):

* binds to 127.0.0.1 only; a request whose Host header is not a loopback name on our port is refused
  (DNS-rebinding guard);
* every request needs the random per-session token (query `token=` for pages/images, the
  `X-DataGate-Token` header for API calls; POST accepts only the header plus a JSON content type, which a
  cross-site form cannot send);
* media is served only for files whose resolved real path is inside `--dataset` (no traversal, no symlink
  escapes) and only for known image/text extensions;
* writes happen only in `--out-dir` (exclude_ids.json, relabel_suggestions.csv); the dataset is never written;
* strict CSP, no external resources, no outbound connections.
"""

from __future__ import annotations

import csv
import hmac
import json
import mimetypes
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from datagate.reporting.evidence_store import load_index
from datagate.viewer.api import ReportIndex
from datagate.viewer.server_paths import safe_relpath

LOOPBACK_NAMES = {"127.0.0.1", "localhost", "[::1]", "::1"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
TEXT_EXTS = {".txt", ".json"}
MEDIA_EXTS = IMAGE_EXTS | TEXT_EXTS
MAX_BODY = 4 * 1024 * 1024
MAX_MEDIA = 32 * 1024 * 1024
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
STATIC = {"app.js": "text/javascript; charset=utf-8", "app.css": "text/css; charset=utf-8"}


class ViewerState:
    def __init__(self, report: dict[str, Any], dataset: Path | None, out_dir: Path, token: str | None = None,
                 evidence: Path | None = None):
        self.index = ReportIndex(report)
        self.dataset = dataset.resolve() if dataset is not None else None
        self.evidence = evidence.resolve() if evidence is not None else None
        ev_index = load_index(evidence) if evidence is not None else None
        self.evidence_files: dict[str, str] = {
            sid: str(v.get("file", "")) for sid, v in (ev_index or {}).get("samples", {}).items()
            if isinstance(v, dict)}
        self.out_dir = out_dir
        self.token = token or secrets.token_urlsafe(24)
        self.lock = threading.Lock()

    def media_path(self, sid: str) -> Path | None:
        """The file behind a known sample id: in the dataset root, else in the --save-evidence folder;
        only if its resolved real path stays inside that root."""
        if not sid or "\x00" in sid or sid not in self.index.known_ids():
            return None
        rel = self.index.media_relpath(sid)
        hit = _inside(self.dataset, rel) if self.dataset is not None and rel is not None else None
        if hit is None and self.evidence is not None and sid in self.evidence_files:
            hit = _inside(self.evidence, safe_relpath(self.evidence_files[sid]))
        return hit

    def media_kind(self, sid: str) -> str | None:
        p = self.media_path(sid)
        if p is None:
            return None
        return "text" if p.suffix.lower() in TEXT_EXTS else "image"

    def export(self, body: dict[str, Any]) -> dict[str, Any]:
        exclude = body.get("exclude") or []
        relabel = body.get("relabel") or []
        if not isinstance(exclude, list) or not isinstance(relabel, list) or len(exclude) + len(relabel) > 200_000:
            raise ValueError("expected lists 'exclude' and 'relabel'")
        known = self.index.known_ids()
        ex_ids: dict[str, str] = {}
        unknown = 0
        for item in exclude:
            sid = item.get("sample_id") if isinstance(item, dict) else item
            if not isinstance(sid, str) or sid not in known:
                unknown += 1
                continue
            reason = item.get("reason") if isinstance(item, dict) else None
            ex_ids[sid] = str(reason or "excluded in datagate view")[:200]
        rows = []
        for item in relabel:
            if not isinstance(item, dict) or item.get("sample_id") not in known:
                unknown += 1
                continue
            rows.append([str(item.get(k, ""))[:200] for k in ("sample_id", "split", "given", "suggested")])
        with self.lock:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            written = []
            ex_path = self.out_dir / "exclude_ids.json"
            ex_path.write_text(json.dumps({
                "generated_by": "datagate view", "source": self.index.target,
                "exclude": sorted(ex_ids), "reasons": {k: ex_ids[k] for k in sorted(ex_ids)},
            }, indent=2), encoding="utf-8")
            written.append(str(ex_path))
            rl_path = self.out_dir / "relabel_suggestions.csv"
            with open(rl_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["sample_id", "split", "given", "suggested"])
                w.writerows(sorted(rows))
            written.append(str(rl_path))
        return {"written": written, "excluded": len(ex_ids), "relabelled": len(rows), "ignored_unknown": unknown}


def _inside(root: Path, rel: str | None) -> Path | None:
    if rel is None:
        return None
    try:
        real = (root / rel).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if real != root and root not in real.parents:
        return None
    if not real.is_file() or real.suffix.lower() not in MEDIA_EXTS:
        return None
    return real


def _static(name: str) -> bytes:
    return (resources.files("datagate.viewer") / "static" / name).read_bytes()


class Handler(BaseHTTPRequestHandler):
    server_version = "datagate-view"
    sys_version = ""
    state: ViewerState  # set on the subclass made by make_server

    def log_message(self, format: str, *args: Any) -> None:
        return

    # ---- guards ---------------------------------------------------------------------------------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return False
        if host.startswith("["):
            name, _, port = host.partition("]")
            name += "]"
            port = port.lstrip(":")
        else:
            name, _, port = host.partition(":")
        return name in LOOPBACK_NAMES and port == str(self.server.server_port)  # type: ignore[attr-defined]

    def _token_ok(self, query: dict[str, list[str]], header_only: bool = False) -> bool:
        given = self.headers.get("X-DataGate-Token") or ("" if header_only else (query.get("token") or [""])[0])
        return bool(given) and hmac.compare_digest(given.encode(), self.state.token.encode())

    def _send(self, status: int, body: bytes, ctype: str = "application/json; charset=utf-8",
              extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj, default=str).encode())

    def _error(self, status: int, msg: str) -> None:
        self._json(status, {"error": msg})

    def _guard(self, header_only: bool = False) -> tuple[str, dict[str, list[str]]] | None:
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        if not self._host_ok():
            self._error(403, "bad host")
            return None
        if not self._token_ok(query, header_only):
            self._error(403, "missing or bad token")
            return None
        return parts.path, query

    # ---- routes --------------------------------------------------------------------------------------
    def do_GET(self) -> None:
        g = self._guard()
        if g is None:
            return
        path, query = g
        st = self.state
        try:
            if path in ("/", "/index.html"):
                html = _static("index.html").decode().replace("__TOKEN__", st.token)
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path.startswith("/static/") and path[8:] in STATIC:
                self._send(200, _static(path[8:]), STATIC[path[8:]])
            elif path == "/api/findings":
                self._json(200, st.index.overview(has_dataset=st.dataset is not None or bool(st.evidence_files)))
            elif path.startswith("/api/finding/"):
                f = st.index.finding(path.rsplit("/", 1)[1])
                self._json(200, f) if f else self._error(404, "no such finding")
            elif path.startswith("/api/pair/"):
                parts = path.split("/")
                if len(parts) != 5 or not parts[4].isdigit():
                    self._error(404, "bad pair path")
                    return
                pair = st.index.pair(parts[3], int(parts[4]), st.media_kind)
                self._json(200, pair) if pair else self._error(404, "no such pair")
            elif path == "/api/media":
                self._media((query.get("sid") or [""])[0])
            elif path == "/api/labels/suspects":
                self._json(200, st.index.suspects())
            else:
                self._error(404, "not found")
        except BrokenPipeError:
            return

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        g = self._guard(header_only=True)
        if g is None:
            return
        path, _ = g
        if path != "/api/export":
            self._error(404, "not found")
            return
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self._error(415, "expected application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._error(413, "body too large")
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            self._json(200, self.state.export(body))
        except (ValueError, AttributeError) as exc:
            self._error(400, str(exc)[:200])

    def do_PUT(self) -> None:
        self._error(405, "method not allowed")

    do_DELETE = do_PUT

    def _media(self, sid: str) -> None:
        p = self.state.media_path(sid)
        if p is None:
            self._error(404, "media not available")
            return
        size = p.stat().st_size
        if size > MAX_MEDIA:
            self._error(413, "file too large to preview")
            return
        ctype = "text/plain; charset=utf-8" if p.suffix.lower() in TEXT_EXTS else \
            (mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        self._send(200, p.read_bytes(), ctype)


def make_server(report: dict[str, Any], dataset: str | Path | None, out_dir: str | Path, port: int = 0,
                token: str | None = None, evidence: str | Path | None = None,
                ) -> tuple[ThreadingHTTPServer, ViewerState, str]:
    state = ViewerState(report, Path(dataset) if dataset else None, Path(out_dir), token,
                        Path(evidence) if evidence else None)
    handler = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={state.token}"
    return server, state, url


def load_report(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "findings" not in data:
        raise ValueError(f"{path} is not a DataGate JSON report")
    return data


def serve_forever(server: ThreadingHTTPServer) -> None:
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()


__all__ = ["ViewerState", "load_report", "make_server", "serve_forever"]
