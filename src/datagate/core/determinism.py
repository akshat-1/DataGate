"""Deterministic hashing / ids / ordering helpers. Never use built-in hash() for persisted values."""

from __future__ import annotations

import re
from collections.abc import Iterable

import xxhash


def h64(data: bytes | str, seed: int = 0) -> int:
    if isinstance(data, str):
        data = data.encode("utf-8", "surrogatepass")
    return xxhash.xxh64_intdigest(data, seed=seed)


def hex_id(*parts: str, length: int = 12) -> str:
    hasher = xxhash.xxh64(seed=0)
    for part in parts:
        hasher.update(part.encode("utf-8", "surrogatepass"))
        hasher.update(b"\x1f")
    return hasher.hexdigest()[:length]


def stable_sorted(values: Iterable[str]) -> list[str]:
    return sorted(set(values))


_DIGITS = re.compile(r"(\d+)")


def natural_key(value: str) -> tuple[tuple[int, int | str], ...]:
    """Sort key that orders 'row2' before 'row10'."""
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in _DIGITS.split(value) if p)
