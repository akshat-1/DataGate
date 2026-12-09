"""Threaded local HTTP server for offline remote-connector tests.

Features: single-range `Range` requests (206), per-route Range disabling, scripted status sequences,
redirects, slow/stalling bodies, HEAD, and a request log for byte accounting assertions.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


@dataclass
class Route:
    body: bytes = b""
    content_type: str = "application/octet-stream"
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    range_ok: bool = True
    redirect: str | None = None
    statuses: list[int] = field(default_factory=list)  # scripted statuses consumed before serving
    chunk_delay: float = 0.0
    chunk_size: int = 64 * 1024
    stall_after: int | None = None  # bytes after which the body stalls (for SIGINT tests)
    handler: Callable[[dict[str, list[str]]], tuple[int, bytes, dict[str, str]]] | None = None


@dataclass
class LoggedRequest:
    method: str
    path: str
    range: str | None
    status: int
    bytes_sent: int
    headers: dict[str, str]


class MockServer:
    def __init__(self, host: str = "127.0.0.1", url_host: str | None = None) -> None:
        self.host = host
        self.url_host = url_host or host  # name used in URLs (may differ from the bind address)
        self.routes: dict[str, Route] = {}
        self.log: list[LoggedRequest] = []
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True  # headers and body go out as separate writes

            def log_message(self, *args: Any) -> None:
                return

            def do_HEAD(self) -> None:
                server._serve(self, head=True)

            def do_GET(self) -> None:
                server._serve(self, head=False)

        class QuietServer(ThreadingHTTPServer):
            def handle_error(self, request: Any, client_address: Any) -> None:
                return  # clients closing early (budget caps) are expected

        self.httpd = QuietServer((host, 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://{self.url_host}:{self.port}"

    def url(self, path: str) -> str:
        return self.base + path

    def add(self, path: str, body: bytes = b"", **kw: Any) -> str:
        self.routes[path] = Route(body=body, **kw)
        return self.url(path)

    def start(self) -> MockServer:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def data_bytes(self) -> int:
        return sum(r.bytes_sent for r in self.log if r.method == "GET")

    def _record(self, req: LoggedRequest) -> None:
        with self._lock:
            self.log.append(req)

    def _serve(self, h: BaseHTTPRequestHandler, head: bool) -> None:
        parts = urlsplit(h.path)
        route = self.routes.get(parts.path)
        hdrs = {k.lower(): v for k, v in h.headers.items()}
        rng = hdrs.get("range")

        def send(status: int, body: bytes, extra: dict[str, str]) -> None:
            h.send_response(status)
            for k, v in extra.items():
                h.send_header(k, v)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            sent = 0
            if not head and body:
                try:
                    if route is not None and (route.chunk_delay or route.stall_after is not None):
                        for i in range(0, len(body), route.chunk_size):
                            if route.stall_after is not None and i >= route.stall_after:
                                time.sleep(30)
                                return
                            h.wfile.write(body[i:i + route.chunk_size])
                            h.wfile.flush()
                            sent += min(route.chunk_size, len(body) - i)
                            time.sleep(route.chunk_delay)
                    else:
                        h.wfile.write(body)
                        sent = len(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            self._record(LoggedRequest(h.command, h.path, rng, status, sent, hdrs))

        if route is None:
            send(404, b"not found", {"Content-Type": "text/plain"})
            return
        if route.statuses:
            status = route.statuses.pop(0)
            send(status, b"scripted", {"Content-Type": "text/plain", **route.headers})
            return
        if route.redirect:
            send(302, b"", {"Location": route.redirect})
            return
        if route.handler is not None:
            status, body, extra = route.handler(parse_qs(parts.query))
            send(status, body, extra)
            return
        body = route.body
        base_headers = {"Content-Type": route.content_type, **route.headers}
        if route.range_ok:
            base_headers["Accept-Ranges"] = "bytes"
        if route.status != 200:
            send(route.status, body, base_headers)
            return
        if rng and route.range_ok and not head:
            m = _RANGE.fullmatch(rng.strip())
            if m:
                start_s, end_s = m.groups()
                size = len(body)
                if start_s == "":
                    start, end = max(0, size - int(end_s)), size - 1
                else:
                    start = int(start_s)
                    end = min(int(end_s), size - 1) if end_s else size - 1
                if start >= size:
                    send(416, b"", {"Content-Range": f"bytes */{size}"})
                    return
                send(206, body[start:end + 1], {**base_headers, "Content-Range": f"bytes {start}-{end}/{size}"})
                return
        send(200, body, base_headers)


def other_host_server() -> MockServer:
    """A second mock server that clients see as a *different host* than 127.0.0.1.

    Linux and Windows route all of 127.0.0.0/8 to loopback, so 127.0.0.2 works; macOS only configures
    127.0.0.1, so there the server binds 127.0.0.1 and is addressed as "localhost".
    """
    if sys.platform == "darwin":
        return MockServer(url_host="localhost").start()
    return MockServer(host="127.0.0.2").start()

