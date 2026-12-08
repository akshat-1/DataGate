"""Secret / URL scrubbing applied to logs, terminal output and every report."""

from __future__ import annotations

import logging
import re
import threading
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SAFE_QUERY_KEYS = frozenset({"id", "export", "gid", "rev", "revision", "dataset", "config", "split"})
_URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"<>]+")
_REDACTED = "***"

_lock = threading.Lock()
_secrets: set[str] = set()


def register_secret(value: str | None) -> None:
    """Remember a loaded credential so it is redacted wherever it might appear."""
    if value and len(value) >= 4:
        with _lock:
            _secrets.add(value)


def scrub_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError:
        return _REDACTED
    if not parts.scheme or not parts.netloc:
        return scrub_secrets(url)
    netloc = parts.hostname or ""
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        query = urlencode([(k, v if k.lower() in SAFE_QUERY_KEYS else _REDACTED) for k, v in pairs], safe="*")
    return scrub_secrets(urlunsplit((parts.scheme, netloc, parts.path, query, "")))


def scrub_secrets(text: str) -> str:
    with _lock:
        secrets = sorted(_secrets, key=len, reverse=True)
    for secret in secrets:
        if secret in text:
            text = text.replace(secret, _REDACTED)
    return text


def scrub_text(text: str) -> str:
    """Scrub every URL embedded in free text, then any registered secret values."""
    return scrub_secrets(_URL_RE.sub(lambda m: scrub_url(m.group(0)), text))


class ScrubFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        record.msg = scrub_text(message)
        record.args = None
        return True


def install_log_scrubbing() -> None:
    root = logging.getLogger("datagate")
    if not any(isinstance(f, ScrubFilter) for f in root.filters):
        root.addFilter(ScrubFilter())
