"""Single metered HTTP client used by every remote connector.

* every body byte flows through the Budget (data reads are reserved *before* they are read),
* credentials are attached per-host from an allowlist and never forwarded across redirects,
* status codes map to typed, actionable errors.
"""

from __future__ import annotations

import email.utils
import io
import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from datagate import __version__
from datagate.connectors.remote.budget import Budget
from datagate.core.errors import (
    AuthRequired,
    BudgetExhausted,
    PrivateOrDeleted,
    RateLimited,
    RemoteAccessError,
    RemoteNotFound,
)
from datagate.core.scrub import scrub_url

log = logging.getLogger("datagate.http")
USER_AGENT = f"datagate/{__version__}"
ErrorHook = Callable[[httpx.Response, str], None]


@dataclass
class HeadInfo:
    url: str
    final_url: str
    status: int
    size: int | None
    accept_ranges: bool
    etag: str | None
    content_type: str | None
    content_disposition: str | None
    last_modified: str | None = None

    @property
    def version(self) -> str | None:
        """Change token for the fingerprint cache: ETag, else Last-Modified."""
        if self.etag:
            return f"etag={self.etag.strip()}"
        if self.last_modified:
            return f"modified={self.last_modified.strip()}"
        return None


@dataclass
class Peek:
    final_url: str
    status: int
    content_type: str
    size: int | None
    accept_ranges: bool
    content_disposition: str | None
    html: str | None


RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def _sleep(seconds: float) -> None:  # module-level so tests can swap it out
    time.sleep(seconds)


@dataclass
class RetryPolicy:
    """Exponential backoff with full jitter (seeded, so runs are reproducible), capped per attempt and in total.

    `sleep` and `clock` are injectable so tests never actually wait.
    """

    max_attempts: int = 6
    max_total: float = 90.0
    base: float = 0.5
    cap: float = 20.0
    seed: int = 0
    sleep: Callable[[float], None] = field(default=lambda seconds: _sleep(seconds))
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def delay(self, attempt: int, retry_after: str | None) -> float | None:
        """Seconds to wait before retry `attempt` (1-based); None when Retry-After asks for longer than allowed."""
        if retry_after:
            wait = _parse_retry_after(retry_after)
            if wait is not None:
                return None if wait > self.max_total else wait
        return self._rng.uniform(0, min(self.cap, self.base * 2 ** (attempt - 1)))


def _parse_retry_after(value: str) -> float | None:
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    import datetime as _dt

    now = _dt.datetime.now(tz=when.tzinfo or _dt.timezone.utc)
    return max(0.0, (when - now).total_seconds())


class HttpClient:
    def __init__(
        self,
        budget: Budget,
        *,
        timeout: float = 30.0,
        auth_hosts: dict[str, dict[str, str]] | None = None,
        retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.budget = budget
        self.auth_hosts = auth_hosts or {}
        self.retries = retries
        self.retry = retry or RetryPolicy()
        self.error_hooks: list[ErrorHook] = []
        self._range_cache: dict[str, bool] = {}
        self.request_count = 0
        self.retried = 0
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 15.0)),
            follow_redirects=False,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
            transport=transport,
        )

    # -- plumbing -----------------------------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def add_auth(self, host_suffix: str, headers: dict[str, str]) -> None:
        self.auth_hosts[host_suffix.lower()] = headers

    def _auth_for(self, url: str) -> dict[str, str]:
        host = (urlsplit(url).hostname or "").lower()
        for suffix, headers in self.auth_hosts.items():
            if host == suffix or host.endswith("." + suffix):
                return dict(headers)
        return {}

    def _send(self, method: str, url: str, headers: dict[str, str] | None = None,
              stream: bool = False, params: dict[str, Any] | None = None) -> httpx.Response:
        current = url
        for _hop in range(10):
            hdrs = {**(headers or {}), **self._auth_for(current)}
            resp = self._send_retrying(method, current, hdrs, stream, params)
            params = None  # params are already part of redirect targets
            if resp.status_code in (301, 302, 303, 307, 308) and "location" in resp.headers:
                resp.close()
                current = urljoin(current, resp.headers["location"])
                if resp.status_code == 303:
                    method = "GET"
                continue
            return resp
        raise RemoteAccessError(f"too many redirects for {scrub_url(url)}")

    def _send_retrying(self, method: str, url: str, headers: dict[str, str], stream: bool,
                       params: dict[str, Any] | None) -> httpx.Response:
        """Retry 429/5xx with exponential backoff + full jitter, honouring Retry-After, within the policy's caps."""
        policy = self.retry
        started = policy.clock()
        attempt = 0
        while True:
            resp = self._send_once(method, url, headers, stream, params)
            if resp.status_code not in RETRY_STATUSES:
                return resp
            attempt += 1
            wait = policy.delay(attempt, resp.headers.get("retry-after"))
            if attempt >= policy.max_attempts or wait is None or policy.clock() - started + wait > policy.max_total:
                return resp  # caller maps the final status to a typed error
            resp.close()
            self.retried += 1
            log.info("HTTP %s from %s; retry %d in %.1fs", resp.status_code, scrub_url(url), attempt, wait)
            policy.sleep(wait)

    def _send_once(self, method: str, url: str, headers: dict[str, str], stream: bool,
                   params: dict[str, Any] | None) -> httpx.Response:
        delay = 0.25
        for attempt in range(self.retries + 1):
            try:
                self.request_count += 1
                req = self._client.build_request(method, url, headers=headers, params=params)
                return self._client.send(req, stream=stream)
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.RemoteProtocolError) as exc:
                if attempt >= self.retries:
                    raise RemoteAccessError(
                        f"network error reaching {scrub_url(url)}: {type(exc).__name__}",
                        hint="check connectivity or retry; use --inspect-only to test reachability cheaply",
                    ) from exc
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    def check(self, resp: httpx.Response, url: str) -> None:
        if resp.status_code < 400:
            return
        for hook in self.error_hooks:
            hook(resp, url)
        safe = scrub_url(url)
        code = resp.status_code
        if code == 401:
            raise AuthRequired(f"authentication required for {safe} (HTTP 401)",
                               hint="set the provider's token environment variable and retry")
        if code == 403:
            raise PrivateOrDeleted(f"access denied for {safe} (HTTP 403)",
                                   hint="the resource is private or requires accepting terms")
        if code in (404, 410):
            raise RemoteNotFound(f"not found: {safe} (HTTP {code})")
        if code == 429:
            raise RateLimited(f"rate limited by {urlsplit(url).hostname} (HTTP 429), still after "
                              f"{self.retry.max_attempts} attempts",
                              hint="wait and re-run (add --cache-dir so unchanged sources are not re-read), "
                                   "or lower --max-samples")
        raise RemoteAccessError(f"HTTP {code} from {safe}")

    # -- metadata -----------------------------------------------------------------------------
    def get_json(self, url: str, params: dict[str, Any] | None = None,
                 headers: dict[str, str] | None = None) -> tuple[Any, httpx.Response]:
        resp = self.get_small(url, params=params, headers=headers)
        try:
            return resp.json(), resp
        except ValueError as exc:
            raise RemoteAccessError(f"invalid JSON from {scrub_url(url)}") from exc

    def get_small(self, url: str, params: dict[str, Any] | None = None,
                  headers: dict[str, str] | None = None, limit: int = 32 * 1024 * 1024) -> httpx.Response:
        """GET a metadata-sized response (listing / API JSON / HTML page). Bytes are recorded."""
        resp = self._send("GET", url, headers=headers, stream=True, params=params)
        try:
            self.check(resp, url)
            buf = bytearray()
            for piece in resp.iter_raw(65536):
                buf += piece
                if len(buf) > limit:
                    raise RemoteAccessError(f"metadata response from {scrub_url(url)} exceeds {limit} bytes")
            self.budget.record_bytes(len(buf))
            resp._content = bytes(buf)  # make .json()/.text usable after streaming
            return resp
        finally:
            resp.close()

    def head(self, url: str) -> HeadInfo:
        resp = self._send("HEAD", url)
        resp.close()
        if resp.status_code == 405:  # HEAD not allowed: fall back to a 1-byte range GET
            return self._head_via_range(url)
        self.check(resp, url)
        size = resp.headers.get("content-length")
        return HeadInfo(
            url=url,
            final_url=str(resp.request.url),
            status=resp.status_code,
            size=int(size) if size and size.isdigit() else None,
            accept_ranges="bytes" in resp.headers.get("accept-ranges", "").lower(),
            etag=resp.headers.get("etag"),
            content_type=resp.headers.get("content-type"),
            content_disposition=resp.headers.get("content-disposition"),
            last_modified=resp.headers.get("last-modified"),
        )

    def peek(self, url: str, params: dict[str, Any] | None = None, html_limit: int = 2 * 1024 * 1024) -> Peek:
        """GET a URL but read the body only if it is an HTML page (interstitials, confirm forms, errors).

        Binary downloads are closed right after the headers arrive, so nothing is transferred.
        """
        resp = self._send("GET", url, stream=True, params=params)
        try:
            ctype = (resp.headers.get("content-type") or "").lower()
            body: str | None = None
            if "text/html" in ctype or resp.status_code >= 400:
                buf = bytearray()
                for piece in resp.iter_raw(65536):
                    buf += piece
                    if len(buf) > html_limit:
                        break
                self.budget.record_bytes(len(buf))
                body = buf.decode("utf-8", "replace")
                resp._content = bytes(buf)  # lets error hooks inspect the page
                self.check(resp, url)
            size = resp.headers.get("content-length")
            return Peek(final_url=str(resp.request.url), status=resp.status_code, content_type=ctype,
                        size=int(size) if size and size.isdigit() and body is None else None,
                        accept_ranges="bytes" in resp.headers.get("accept-ranges", "").lower(),
                        content_disposition=resp.headers.get("content-disposition"), html=body)
        finally:
            resp.close()

    def _head_via_range(self, url: str) -> HeadInfo:
        resp = self._send("GET", url, headers={"Range": "bytes=0-0"}, stream=True)
        try:
            self.check(resp, url)
            total = _total_from_content_range(resp.headers.get("content-range"))
            if total is None:
                cl = resp.headers.get("content-length")
                total = int(cl) if cl and cl.isdigit() and resp.status_code == 200 else None
            return HeadInfo(url, str(resp.request.url), resp.status_code, total, resp.status_code == 206,
                            resp.headers.get("etag"), resp.headers.get("content-type"),
                            resp.headers.get("content-disposition"), resp.headers.get("last-modified"))
        finally:
            resp.close()

    # -- data ---------------------------------------------------------------------------------
    def note_range(self, url: str, supported: bool) -> None:
        self._range_cache[url] = supported

    def supports_range(self, url: str) -> bool:
        if url in self._range_cache:
            return self._range_cache[url]
        self.budget.charge_bytes(1)
        resp = self._send("GET", url, headers={"Range": "bytes=0-0"}, stream=True)
        try:
            self.check(resp, url)
            ok = resp.status_code == 206
        finally:
            resp.close()
        self._range_cache[url] = ok
        return ok

    def fetch_range(self, url: str, start: int, end_inclusive: int) -> bytes:
        n = end_inclusive - start + 1
        if n <= 0:
            return b""
        self.budget.charge_bytes(n)
        resp = self._send("GET", url, headers={"Range": f"bytes={start}-{end_inclusive}"}, stream=True)
        try:
            self.check(resp, url)
            if resp.status_code != 206:
                raise RemoteAccessError(f"host ignored Range request for {scrub_url(url)}")
            buf = bytearray()
            for piece in resp.iter_raw(65536):
                buf += piece
                if len(buf) > n:
                    break
            return bytes(buf[:n])
        finally:
            resp.close()

    def open_stream(self, url: str, headers: dict[str, str] | None = None) -> HttpStreamReader:
        resp = self._send("GET", url, headers=headers, stream=True)
        try:
            self.check(resp, url)
        except Exception:
            resp.close()
            raise
        return HttpStreamReader(resp, self.budget)


def _total_from_content_range(value: str | None) -> int | None:
    if not value or "/" not in value:
        return None
    total = value.rsplit("/", 1)[1].strip()
    return int(total) if total.isdigit() else None


class HttpStreamReader(io.RawIOBase):
    """Sequential, metered body reader. Raises BudgetExhausted once the byte cap is reached."""

    def __init__(self, resp: httpx.Response, budget: Budget) -> None:
        self._resp = resp
        self._budget = budget
        self._iter: Iterator[bytes] = resp.iter_raw(65536)
        self._buf = b""
        self.headers = resp.headers
        self.final_url = str(resp.request.url)

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        if not self._buf:
            try:
                self._buf = next(self._iter)
            except StopIteration:
                return 0
            except httpx.HTTPError as exc:
                raise RemoteAccessError(f"stream interrupted: {type(exc).__name__}") from exc
        want = min(len(b), len(self._buf))
        allowed = self._budget.allowance(want)
        if allowed <= 0:
            raise BudgetExhausted(self._budget.exhausted_reason or "byte cap reached")
        self._budget.charge_bytes(allowed)
        b[:allowed] = self._buf[:allowed]
        self._buf = self._buf[allowed:]
        return allowed

    def close(self) -> None:
        try:
            self._resp.close()
        finally:
            super().close()
