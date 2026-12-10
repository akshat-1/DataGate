"""`datagate ui`: a local browser app to run audits and read the results.

Pick a folder (built-in folder browser), paste a link (Hugging Face, Kaggle, Google Drive, HTTP(S), s3/gs/az),
or point at training code, then read the findings grouped by severity with plain-language explanations and
download HTML / JSON / SARIF reports.

Security model, the same as `datagate view`:

* binds to 127.0.0.1 only; requests whose Host header is not a loopback name on our port are refused
  (DNS-rebinding guard);
* every request needs the random per-session token (query `token=` for the page and downloads, the
  `X-DataGate-Token` header for API calls; POST accepts only the header plus a JSON body, which a
  cross-site form cannot send);
* strict CSP, no external resources; the folder browser only lists names and sizes, it never reads files;
* audits are read-only: nothing is written except the reports you download.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import string
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

LOOPBACK_NAMES = {"127.0.0.1", "localhost", "[::1]", "::1"}
MAX_BODY = 256 * 1024
MAX_LISTING = 2000
MAX_JOBS_KEPT = 20
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
STATIC = {"ui.js": "text/javascript; charset=utf-8", "ui.css": "text/css; charset=utf-8"}
PRESETS = ("quick", "standard", "strict")
REMOTE_MODES = ("bounded", "full-stream", "inspect-only")


def _static(name: str) -> bytes:
    return (resources.files("datagate.webui") / "static" / name).read_bytes()


# ---- folder browser ------------------------------------------------------------------------------------
def _roots() -> list[str]:
    if sys.platform == "win32":
        return [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
    return ["/"]


def browse(path: str | None) -> dict[str, Any]:
    """Subfolders and files of `path` (names and sizes only; nothing is opened)."""
    home = str(Path.home())
    p = Path(os.path.expanduser(path)) if path else Path.home()
    try:
        p = p.resolve()
    except (OSError, RuntimeError):
        pass
    if not p.is_dir():
        raise ValueError(f"not a folder: {p}")
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    truncated = False
    try:
        with os.scandir(p) as it:
            for entry in it:
                if len(dirs) + len(files) >= MAX_LISTING:
                    truncated = True
                    break
                try:
                    if entry.is_dir():
                        dirs.append({"name": entry.name, "hidden": entry.name.startswith(".")})
                    elif entry.is_file():
                        files.append({"name": entry.name, "size": entry.stat().st_size,
                                      "hidden": entry.name.startswith(".")})
                except OSError:
                    continue
    except PermissionError as exc:
        raise ValueError(f"permission denied: {p}") from exc
    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "sep": os.sep, "home": home, "roots": _roots(),
            "dirs": dirs, "files": files, "truncated": truncated}


def detect(target: str) -> dict[str, Any]:
    """What DataGate would make of a target string, without touching it beyond a stat."""
    from datagate.connectors.remote.resolver import resolve
    from datagate.core.errors import DataGateError

    target = target.strip()
    if not target:
        return {"ok": False, "message": "Enter a folder, file or link."}
    try:
        spec = resolve(target)
    except DataGateError as exc:
        return {"ok": False, "message": str(exc)}
    labels = {"local": "Local folder / file", "huggingface": "Hugging Face dataset", "kaggle": "Kaggle",
              "gdrive": "Google Drive", "http": "Web link (HTTP)", "cloud": "Cloud bucket (S3 / GCS / Azure)"}
    if spec.provider == "local":
        exists = Path(os.path.expanduser(target)).exists()
        if not exists:
            return {"ok": False, "provider": "local", "message": "That path does not exist on this computer."}
    label = labels.get(spec.provider, spec.provider)
    if spec.kind:
        label += f" ({spec.kind})"
    return {"ok": True, "provider": spec.provider, "label": label, "remote": spec.provider != "local"}


# ---- jobs ----------------------------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    request: dict[str, Any]
    title: str
    status: str = "queued"  # queued | running | done | error
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    hint: str | None = None
    report: Any = None  # AuditReport
    report_json: dict[str, Any] | None = None

    def public(self, with_report: bool = False) -> dict[str, Any]:
        now = time.time()
        out: dict[str, Any] = {
            "id": self.id, "title": self.title, "status": self.status, "error": self.error, "hint": self.hint,
            "created": self.created,
            "elapsed": round((self.finished or now) - (self.started or now), 1) if self.started else 0.0,
            "mode": self.request.get("mode"),
        }
        if self.report_json is not None:
            out["summary"] = {"counts": self.report_json.get("counts_by_severity", {}),
                              "findings": len(self.report_json.get("findings", [])),
                              "exit_code": self.report_json.get("exit_code")}
            if with_report:
                out["report"] = self.report_json
        return out


def _opt_int(v: Any, name: str, lo: int = 1) -> int | None:
    if v in (None, ""):
        return None
    try:
        n = int(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a whole number") from exc
    if n < lo:
        raise ValueError(f"{name} must be at least {lo}")
    return n


def _opt_float(v: Any, name: str) -> float | None:
    if v in (None, ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _opt_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def validate_request(body: dict[str, Any]) -> dict[str, Any]:
    mode = body.get("mode")
    if mode not in ("dataset", "code"):
        raise ValueError("mode must be 'dataset' or 'code'")
    preset = body.get("preset") or "standard"
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {', '.join(PRESETS)}")
    req: dict[str, Any] = {"mode": mode, "preset": preset}
    code = _opt_str(body.get("code"))
    if mode == "code":
        if not code:
            raise ValueError("choose a folder or .py file with training code")
        if not Path(os.path.expanduser(code)).exists():
            raise ValueError(f"code path does not exist: {code}")
        req["code"] = os.path.expanduser(code)
        req["target_columns"] = [c.strip() for c in str(body.get("target_columns") or "").split(",") if c.strip()]
        return req
    target = _opt_str(body.get("target"))
    if not target:
        raise ValueError("choose a dataset folder or paste a link")
    det = detect(target)
    if not det.get("ok"):
        raise ValueError(det.get("message") or "unsupported target")
    req["target"] = os.path.expanduser(target) if det["provider"] == "local" else target
    if code:
        if not Path(os.path.expanduser(code)).exists():
            raise ValueError(f"code path does not exist: {code}")
        req["code"] = os.path.expanduser(code)
    remote_mode = body.get("remote_mode") or "bounded"
    if remote_mode not in REMOTE_MODES:
        raise ValueError(f"remote mode must be one of {', '.join(REMOTE_MODES)}")
    req["remote_mode"] = remote_mode
    req["max_samples"] = _opt_int(body.get("max_samples"), "max samples")
    req["max_download_mb"] = _opt_float(body.get("max_download_mb"), "max download (MB)")
    req["splits"] = [s.strip() for s in str(body.get("splits") or "").split(",") if s.strip()] or None
    req["anon"] = bool(body.get("anon"))
    for col in ("label_column", "text_column", "image_column", "split_column", "group_column", "time_column"):
        req[col] = _opt_str(body.get(col))
    req["semantic"] = bool(body.get("semantic"))
    return req


def run_request(req: dict[str, Any]) -> Any:
    """Run one validated request in this thread and return the AuditReport."""
    from datagate.config.loader import resolve_config
    from datagate.core.engine import code_only_report, run_audit, run_code_checks
    from datagate.core.errors import UsageError

    started = time.perf_counter()
    if req["mode"] == "code":
        cfg = resolve_config(None, {"preset": req["preset"],
                                    "code": {"target_columns": req.get("target_columns") or None}})
        findings, analysis = run_code_checks(cfg, [req["code"]], None)
        if analysis is not None and not analysis.files:
            raise UsageError(f"no Python files found under {req['code']}")
        return code_only_report(req["code"], findings, cfg, started,
                                code_files=len(analysis.files) if analysis is not None else None)
    overrides: dict[str, Any] = {
        "preset": req["preset"],
        "dataset": {"label_column": req.get("label_column"), "text_column": req.get("text_column"),
                    "image_column": req.get("image_column"), "split_column": req.get("split_column"),
                    "group_column": req.get("group_column"), "timestamp_column": req.get("time_column")},
        "remote": {"mode": req["remote_mode"], "max_samples": req.get("max_samples"),
                   "max_download_mb": req.get("max_download_mb"), "anon": True if req.get("anon") else None},
        "semantic": {"enabled": True if req.get("semantic") else None},
    }
    cfg = resolve_config(None, overrides)
    return run_audit(req["target"], cfg, split_filter=req.get("splits"),
                     code_paths=[req["code"]] if req.get("code") else None)


def _title(req: dict[str, Any]) -> str:
    if req["mode"] == "code":
        return f"Code check · {Path(req['code']).name or req['code']}"
    t = req["target"]
    name = t.rstrip("/\\").rsplit("/", 1)[-1].rsplit("\\", 1)[-1] if "://" not in t else t
    return f"Dataset audit · {name}" + (" + code" if req.get("code") else "")


class UIState:
    def __init__(self, token: str | None = None, runner: Any = None):
        self.token = token or secrets.token_urlsafe(24)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="datagate-ui-job")
        self.runner = runner or run_request

    def submit(self, body: dict[str, Any]) -> Job:
        req = validate_request(body)
        job = Job(id=uuid.uuid4().hex[:12], request=req, title=_title(req))
        with self.lock:
            self.jobs[job.id] = job
            for old in sorted(self.jobs.values(), key=lambda j: j.created)[:-MAX_JOBS_KEPT]:
                if old.status in ("done", "error"):
                    del self.jobs[old.id]
        self.pool.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        from datagate.core.errors import DataGateError

        job.status, job.started = "running", time.time()
        try:
            report = self.runner(job.request)
            job.report = report
            job.report_json = json.loads(report.model_dump_json())
            job.status = "done"
        except DataGateError as exc:
            job.status, job.error = "error", str(exc)
            job.hint = getattr(exc, "hint", None)
        except Exception as exc:  # report, keep serving
            job.status, job.error = "error", f"{type(exc).__name__}: {exc}"
            job.hint = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:500]
        finally:
            job.finished = time.time()

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def listing(self) -> list[dict[str, Any]]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.public() for j in jobs]


def rules_catalogue() -> dict[str, Any]:
    from datagate.core.rules import RULES

    return {code: {"title": r.title, "description": r.description, "category": r.category.value}
            for code, r in RULES.items()}


def render_download(job: Job, fmt: str) -> tuple[bytes, str, str] | None:
    if job.report is None:
        return None
    stem = "datagate-report"
    if fmt == "json":
        from datagate.reporting.json_out import to_json

        return to_json(job.report).encode(), "application/json; charset=utf-8", f"{stem}.json"
    if fmt == "html":
        from datagate.reporting.html import render_html

        return render_html(job.report).encode(), "text/html; charset=utf-8", f"{stem}.html"
    if fmt == "sarif":
        from datagate.reporting.sarif import to_sarif

        return (json.dumps(to_sarif(job.report), indent=2).encode(), "application/sarif+json",
                f"{stem}.sarif")
    return None


# ---- HTTP ----------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "datagate-ui"
    sys_version = ""
    state: UIState

    def log_message(self, format: str, *args: Any) -> None:
        return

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

    def do_GET(self) -> None:
        g = self._guard()
        if g is None:
            return
        path, query = g
        st = self.state
        q = {k: (v or [""])[0] for k, v in query.items()}
        try:
            if path in ("/", "/index.html"):
                html = _static("index.html").decode().replace("__TOKEN__", st.token)
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path.startswith("/static/") and path[8:] in STATIC:
                self._send(200, _static(path[8:]), STATIC[path[8:]])
            elif path == "/api/info":
                from datagate import __version__

                self._json(200, {"version": __version__, "home": str(Path.home()), "cwd": os.getcwd(),
                                 "presets": list(PRESETS), "remote_modes": list(REMOTE_MODES)})
            elif path == "/api/rules":
                self._json(200, rules_catalogue())
            elif path == "/api/browse":
                try:
                    self._json(200, browse(q.get("path") or None))
                except ValueError as exc:
                    self._error(400, str(exc))
            elif path == "/api/detect":
                self._json(200, detect(q.get("target", "")))
            elif path == "/api/jobs":
                self._json(200, st.listing())
            elif path.startswith("/api/jobs/"):
                parts = path.split("/")
                job = st.get(parts[3]) if len(parts) >= 4 else None
                if job is None:
                    self._error(404, "no such run")
                elif len(parts) == 4:
                    self._json(200, job.public(with_report=True))
                elif len(parts) == 5 and parts[4] == "download":
                    out = render_download(job, q.get("format", "html"))
                    if out is None:
                        self._error(404, "report not available")
                        return
                    body, ctype, name = out
                    self._send(200, body, ctype,
                               {"Content-Disposition": f"attachment; filename=\"{name}\"; "
                                                       f"filename*=UTF-8''{quote(name)}"})
                else:
                    self._error(404, "not found")
            else:
                self._error(404, "not found")
        except BrokenPipeError:
            return

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        # Read the body before any rejection: answering while the client is still sending makes Windows
        # reset the connection, and the client never sees the error.
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self.close_connection = True
            self._error(413, "body too large")
            return
        raw = self.rfile.read(length) if length else b""
        g = self._guard(header_only=True)
        if g is None:
            return
        path, _ = g
        if path != "/api/run":
            self._error(404, "not found")
            return
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            self._error(415, "expected application/json")
            return
        try:
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            job = self.state.submit(body)
            self._json(202, job.public())
        except ValueError as exc:
            self._error(400, str(exc)[:500])

    def do_PUT(self) -> None:
        self._error(405, "method not allowed")

    do_DELETE = do_PUT


def make_server(port: int = 0, token: str | None = None, runner: Any = None,
                ) -> tuple[ThreadingHTTPServer, UIState, str]:
    state = UIState(token, runner)
    handler = type("BoundUIHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={state.token}"
    return server, state, url


def serve_forever(server: ThreadingHTTPServer) -> None:
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()


__all__ = ["UIState", "browse", "detect", "make_server", "serve_forever", "validate_request"]
