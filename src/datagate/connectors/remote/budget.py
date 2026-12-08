"""Hard budget guard: byte/sample caps, zip-bomb & row caps, and leak-proof temp staging."""

from __future__ import annotations

import atexit
import io
import os
import shutil
import signal
import tempfile
import threading
import weakref
from pathlib import Path
from types import FrameType, TracebackType
from typing import IO

from datagate.core.errors import BudgetExhausted, MemberTooLarge

MB = 1024 * 1024
TEMP_PREFIX = "datagate-"


class Budget:
    """Thread-safe counter shared by every remote read of one audit.

    Bytes are *reserved before* a read so `bytes_transferred` never exceeds `max_bytes`.
    """

    def __init__(
        self,
        max_bytes: int | None = None,
        max_samples: int | None = None,
        max_member_bytes: int | None = 1024 * MB,
        max_row_bytes: int | None = 1 * MB,
        max_compression_ratio: float | None = 200.0,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_samples = max_samples
        self.max_member_bytes = max_member_bytes
        self.max_row_bytes = max_row_bytes
        self.max_compression_ratio = max_compression_ratio
        self.bytes_transferred = 0
        self.samples_scanned = 0
        self.exhausted_reason: str | None = None
        self._lock = threading.Lock()

    # -- bytes --------------------------------------------------------------------------------
    @property
    def remaining_bytes(self) -> int | None:
        if self.max_bytes is None:
            return None
        return max(0, self.max_bytes - self.bytes_transferred)

    def allowance(self, wanted: int) -> int:
        """How many of `wanted` bytes may still be read; marks the budget exhausted when short."""
        rem = self.remaining_bytes
        if rem is None:
            return wanted
        if rem < wanted and self.max_bytes is not None:
            self.exhausted_reason = self.exhausted_reason or f"--max-download-mb cap ({self.max_bytes / MB:g} MB)"
        return min(wanted, rem)

    def charge_bytes(self, n: int) -> None:
        with self._lock:
            if self.max_bytes is not None and self.bytes_transferred + n > self.max_bytes:
                self.exhausted_reason = self.exhausted_reason or f"--max-download-mb cap ({self.max_bytes / MB:g} MB)"
                raise BudgetExhausted(self.exhausted_reason)
            self.bytes_transferred += n

    def record_bytes(self, n: int) -> None:
        """Count bytes already received (e.g. metadata responses) without enforcing the cap."""
        with self._lock:
            self.bytes_transferred += n

    # -- samples ------------------------------------------------------------------------------
    def take_samples(self, n: int) -> int:
        with self._lock:
            if self.max_samples is None:
                self.samples_scanned += n
                return n
            allowed = max(0, min(n, self.max_samples - self.samples_scanned))
            self.samples_scanned += allowed
            if allowed < n or self.samples_scanned >= self.max_samples:
                self.exhausted_reason = self.exhausted_reason or f"--max-samples cap ({self.max_samples})"
            return allowed

    @property
    def samples_left(self) -> int | None:
        if self.max_samples is None:
            return None
        return max(0, self.max_samples - self.samples_scanned)

    @property
    def exhausted(self) -> bool:
        return self.exhausted_reason is not None

    # -- archive / row guards -----------------------------------------------------------------
    def check_member(self, name: str, declared_size: int | None, compressed_size: int | None = None) -> None:
        if declared_size is not None and self.max_member_bytes is not None and declared_size > self.max_member_bytes:
            raise MemberTooLarge(name, f"declares {declared_size} bytes (> {self.max_member_bytes} cap)")
        if (declared_size and compressed_size and self.max_compression_ratio
                and declared_size / max(compressed_size, 1) > self.max_compression_ratio):
            raise MemberTooLarge(
                name, f"compression ratio {declared_size / max(compressed_size, 1):.0f}x exceeds "
                f"{self.max_compression_ratio:g}x (possible zip bomb)")

    def check_row(self, name: str, size: int) -> bool:
        return self.max_row_bytes is None or size <= self.max_row_bytes


class MeteredReader(io.RawIOBase):
    """Counts *decompressed* output bytes and enforces the per-member cap (declared sizes can lie)."""

    def __init__(self, raw: IO[bytes], name: str, limit: int | None) -> None:
        self._raw = raw
        self.name = name
        self.limit = limit
        self.count = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self._raw.read(len(b))
        n = len(data)
        self.count += n
        if self.limit is not None and self.count > self.limit:
            raise MemberTooLarge(self.name, f"decompressed past the {self.limit}-byte cap")
        b[:n] = data
        return n

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


# ---- staging ---------------------------------------------------------------------------------
_active: set[str] = set()
_active_lock = threading.Lock()
_handlers_installed = False


def _cleanup_all() -> None:
    with _active_lock:
        paths = list(_active)
        _active.clear()
    for p in paths:
        shutil.rmtree(p, ignore_errors=True)


def _on_term(signum: int, frame: FrameType | None) -> None:
    _cleanup_all()
    raise SystemExit(128 + signum)


def install_signal_cleanup() -> None:
    """Install SIGTERM cleanup (SIGINT already raises KeyboardInterrupt, which unwinds Staging)."""
    global _handlers_installed
    if _handlers_installed or threading.current_thread() is not threading.main_thread():
        return
    atexit.register(_cleanup_all)
    signal.signal(signal.SIGTERM, _on_term)
    _handlers_installed = True


atexit.register(_cleanup_all)


class Staging:
    """Bounded ephemeral directory, wiped on normal exit, exception, SIGINT or SIGTERM."""

    def __init__(self, budget: Budget | None = None) -> None:
        self.budget = budget
        self.path: Path | None = None
        self._finalizer: weakref.finalize | None = None
        self.bytes_written = 0

    def __enter__(self) -> Staging:
        self.open()
        return self

    def open(self) -> Path:
        if self.path is None:
            path = tempfile.mkdtemp(prefix=f"{TEMP_PREFIX}{os.getpid()}-")
            with _active_lock:
                _active.add(path)
            self.path = Path(path)
            self._finalizer = weakref.finalize(self, shutil.rmtree, path, True)
        return self.path

    def new_path(self, name: str) -> Path:
        base = self.open()
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[-120:] or "file"
        candidate = base / safe
        i = 1
        while candidate.exists():
            candidate = base / f"{i}_{safe}"
            i += 1
        return candidate

    def cleanup(self) -> None:
        if self.path is not None:
            shutil.rmtree(self.path, ignore_errors=True)
            with _active_lock:
                _active.discard(str(self.path))
            if self._finalizer is not None:
                self._finalizer.detach()
            self.path = None

    def __exit__(self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None) -> None:
        self.cleanup()


def stale_temp_dirs() -> list[Path]:
    """`datagate-<pid>-*` dirs whose owning process is gone."""
    out = []
    root = Path(tempfile.gettempdir())
    for p in root.glob(f"{TEMP_PREFIX}*"):
        try:
            pid = int(p.name[len(TEMP_PREFIX):].split("-", 1)[0])
        except ValueError:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            out.append(p)
        except PermissionError:
            continue
    return sorted(out)
