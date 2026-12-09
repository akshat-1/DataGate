"""Path hygiene for media requests (kept separate so it can be unit-tested exhaustively)."""

from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath


def safe_relpath(rel: str) -> str | None:
    """A relative POSIX path with no '..', no drive / root, no NUL; else None.

    The server additionally resolves the path and checks the real path is inside the dataset root, so
    symlinks pointing outside are refused too.
    """
    if not rel or "\x00" in rel or len(rel) > 4096:
        return None
    rel = rel.replace("\\", "/")
    p = PurePosixPath(rel)
    if p.is_absolute() or PureWindowsPath(rel).drive or any(part == ".." for part in p.parts):
        return None
    return str(p)
