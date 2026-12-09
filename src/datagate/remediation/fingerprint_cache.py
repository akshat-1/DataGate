"""Fingerprint cache: reuse results for unchanged sources and detect upstream drift.

One SQLite file per cache directory (opt-in: `--cache-dir`, `cache.dir` or `DATAGATE_CACHE_DIR`). Per source it keeps:

* the file validators seen by the last audit (size plus a change token: mtime / ETag / HF oid / ZIP CRC),
* the last report per effective configuration, reused verbatim when every validator is unchanged and strong,
* per-sample 64-bit content hashes and labels for drift checks. Raw media and text are never stored.

The cache is bounded (`cache.max_mb`, least-recently-used sources are evicted) and safe to delete at any time.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datagate import __version__
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Severity

DB_NAME = "fingerprints.sqlite"
SCHEMA_VERSION = "1"
MAX_SAMPLES_PER_SOURCE = 500_000
SAMPLE_ROW_BYTES = 64  # rough on-disk cost per sample row, for the size cap

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sources(source TEXT PRIMARY KEY, validators TEXT NOT NULL, scanned REAL NOT NULL,
                                   used REAL NOT NULL);
CREATE TABLE IF NOT EXISTS scans(source TEXT NOT NULL, config TEXT NOT NULL, validators TEXT NOT NULL,
                                 report TEXT NOT NULL, created REAL NOT NULL, PRIMARY KEY(source, config));
CREATE TABLE IF NOT EXISTS samples(source TEXT NOT NULL, sample_id TEXT NOT NULL, content INTEGER,
                                   label TEXT, PRIMARY KEY(source, sample_id)) WITHOUT ROWID;
"""


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "datagate"


def resolve_cache_dir(configured: str | None) -> Path | None:
    """Explicit setting, else DATAGATE_CACHE_DIR; caching is off when neither is set."""
    value = configured or os.environ.get("DATAGATE_CACHE_DIR")
    return Path(value).expanduser() if value else None


def config_fingerprint(raw_config: dict[str, Any], split_filter: list[str] | None, extra: str = "") -> str:
    """Hash of everything that can change data findings (not report formats, code paths or worker counts).

    `extra` carries content digests of files the config only names by path (fix manifests)."""
    relevant = {k: v for k, v in raw_config.items() if k not in ("report", "code", "workers", "cache")}
    blob = json.dumps({"cfg": relevant, "splits": sorted(split_filter or []), "tool": __version__, "extra": extra},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


@dataclass
class Validators:
    files: dict[str, str]  # path -> "size=...;<token>"
    strong: bool  # every file has a change token beyond its size

    def to_json(self) -> str:
        return json.dumps(self.files, sort_keys=True)


def collect_validators(adapter: Any) -> Validators:
    """Change tokens for every file of the source; plans the adapter's layout if it has not yet done so."""
    files: dict[str, str] = {}
    strong = True
    plan = getattr(adapter, "plan", None)
    if callable(plan):
        plan()
    tree = getattr(adapter, "tree", None)
    if tree is not None:
        for e in tree.walk():
            files[e.path] = f"size={e.size};{e.version or ''}"
            strong = strong and bool(e.version)
    info = getattr(adapter, "info", None)
    for path, token in (getattr(info, "versions", None) or {}).items():
        if path not in files:  # whole-object tokens for sources whose tree lists members (a remote archive)
            files[f"<object>{path}"] = token
    if not files:
        strong = False
    return Validators(files, strong)


@dataclass
class DriftSummary:
    changed: list[str]
    added: list[str]
    removed: list[str]
    previous_scan: float
    content_changed: list[str]  # sample ids whose content hash differs
    content_compared: int

    @property
    def any(self) -> bool:
        return bool(self.changed or self.added or self.removed or self.content_changed)


class FingerprintCache:
    def __init__(self, directory: Path, *, max_mb: float = 512.0) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass
        self.path = directory / DB_NAME
        self.max_bytes = int(max_mb * 1024 * 1024)
        self._db = sqlite3.connect(self.path, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        row = self._db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
        if row is None:
            self._db.execute("INSERT INTO meta VALUES('schema', ?)", (SCHEMA_VERSION,))
            self._db.commit()
        elif row[0] != SCHEMA_VERSION:
            self._reset()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> FingerprintCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _reset(self) -> None:
        self._db.executescript("DELETE FROM sources; DELETE FROM scans; DELETE FROM samples;")
        self._db.execute("INSERT OR REPLACE INTO meta VALUES('schema', ?)", (SCHEMA_VERSION,))
        self._db.commit()

    # -- reuse ---------------------------------------------------------------------------------
    def lookup(self, source: str, config: str, validators: Validators) -> str | None:
        """Cached report JSON when the source is provably unchanged (strong, identical validators)."""
        if not validators.strong:
            return None
        row = self._db.execute("SELECT validators, report FROM scans WHERE source=? AND config=?",
                               (source, config)).fetchone()
        if row is None or row[0] != validators.to_json():
            return None
        self._db.execute("UPDATE sources SET used=? WHERE source=?", (time.time(), source))
        self._db.commit()
        return str(row[1])

    # -- drift ---------------------------------------------------------------------------------
    def drift(self, source: str, validators: Validators,
              samples: Iterable[tuple[str, int | None, str | None]]) -> DriftSummary | None:
        """Differences against the previous audit of this source (any configuration); None if never seen."""
        row = self._db.execute("SELECT validators, scanned FROM sources WHERE source=?", (source,)).fetchone()
        if row is None:
            return None
        before: dict[str, str] = json.loads(row[0])
        now = validators.files
        changed = sorted(p for p in now.keys() & before.keys() if now[p] != before[p])
        added = sorted(now.keys() - before.keys())
        removed = sorted(before.keys() - now.keys())
        content_changed: list[str] = []
        compared = 0
        cur = self._db.cursor()
        batch: list[tuple[str, int | None]] = []

        def flush() -> None:
            nonlocal compared
            if not batch:
                return
            marks = ",".join("?" * len(batch))
            prev = dict(cur.execute(f"SELECT sample_id, content FROM samples WHERE source=? AND sample_id IN ({marks})",
                                    (source, *[s for s, _ in batch])).fetchall())
            for sid, content in batch:
                if sid in prev and prev[sid] is not None and content is not None:
                    compared += 1
                    if prev[sid] != content:
                        content_changed.append(sid)
            batch.clear()

        for sid, content, _label in samples:
            batch.append((sid, content))
            if len(batch) >= 500:
                flush()
        flush()
        return DriftSummary(changed, added, removed, float(row[1]), content_changed, compared)

    # -- save ----------------------------------------------------------------------------------
    def save(self, source: str, config: str, validators: Validators, report_json: str,
             samples: Iterable[tuple[str, int | None, str | None]]) -> None:
        now = time.time()
        db = self._db
        with db:
            db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?,?)", (source, validators.to_json(), now, now))
            db.execute("INSERT OR REPLACE INTO scans VALUES(?,?,?,?,?)",
                       (source, config, validators.to_json(), report_json, now))
            db.execute("DELETE FROM samples WHERE source=?", (source,))
            db.executemany("INSERT OR REPLACE INTO samples VALUES(?,?,?,?)",
                           ((source, sid, content, label) for sid, content, label in _capped(samples)))
        self._evict()

    def _logical_bytes(self) -> int:
        reports = self._db.execute("SELECT COALESCE(SUM(LENGTH(report) + LENGTH(validators)), 0) FROM scans").fetchone()
        rows = self._db.execute("SELECT COUNT(*) FROM samples").fetchone()
        return int(reports[0]) + int(rows[0]) * SAMPLE_ROW_BYTES

    def _evict(self) -> None:
        evicted = False
        while self._logical_bytes() > self.max_bytes:
            row = self._db.execute("SELECT source FROM sources ORDER BY used LIMIT 1").fetchone()
            if row is None:
                break
            self.forget(row[0], commit=False)
            evicted = True
        if evicted:
            self._db.commit()
            self._db.execute("VACUUM")

    def forget(self, source: str, *, commit: bool = True) -> None:
        for table in ("sources", "scans", "samples"):
            self._db.execute(f"DELETE FROM {table} WHERE source=?", (source,))
        if commit:
            self._db.commit()

    # -- maintenance -----------------------------------------------------------------------------
    def info(self) -> dict[str, Any]:
        q = self._db.execute
        return {
            "path": str(self.path),
            "sources": q("SELECT COUNT(*) FROM sources").fetchone()[0],
            "reports": q("SELECT COUNT(*) FROM scans").fetchone()[0],
            "samples": q("SELECT COUNT(*) FROM samples").fetchone()[0],
            "size_bytes": sum(p.stat().st_size for p in self.directory.glob(DB_NAME + "*") if p.is_file()),
            "max_bytes": self.max_bytes,
            "entries": [{"source": s, "files": len(json.loads(v)), "last_scan": t}
                        for s, v, t in q("SELECT source, validators, scanned FROM sources ORDER BY scanned DESC")],
        }

    def clear(self) -> None:
        self._reset()
        self._db.execute("VACUUM")


def drift_finding(drift: DriftSummary, *, pinned: bool, max_evidence: int) -> Finding:
    def names(paths: list[str]) -> list[str]:
        return [p.removeprefix("<object>") for p in paths[:50]]

    parts = []
    if drift.changed:
        parts.append(f"{len(drift.changed)} file(s) changed")
    if drift.added:
        parts.append(f"{len(drift.added)} added")
    if drift.removed:
        parts.append(f"{len(drift.removed)} removed")
    if drift.content_changed:
        parts.append(f"{len(drift.content_changed)} of {drift.content_compared} re-scanned samples have different "
                     "content")
    when = datetime.fromtimestamp(drift.previous_scan, tz=timezone.utc).replace(microsecond=0)
    summary = f"upstream data changed since the previous audit ({when.isoformat()}): " + ", ".join(parts)
    if pinned:
        summary += "; the source pins a commit, so the same revision now serves different bytes"
    evidence = [Evidence(sample_id=sid, detail="content hash differs from the previous audit")
                for sid in drift.content_changed[:max_evidence]]
    files = len(drift.changed) + len(drift.added) + len(drift.removed)
    return make_finding(
        "UPSTREAM_DRIFT", summary, affected_count=files or len(drift.content_changed), evidence=evidence,
        severity=Severity.HIGH if pinned else None, max_evidence=max_evidence,
        details={"changed_files": names(drift.changed), "added_files": names(drift.added),
                 "removed_files": names(drift.removed), "previous_audit": when.isoformat(),
                 "samples_compared": drift.content_compared, "samples_changed": len(drift.content_changed)})


def _capped(samples: Iterable[tuple[str, int | None, str | None]]) -> Iterator[tuple[str, int | None, str | None]]:
    for i, row in enumerate(samples):
        if i >= MAX_SAMPLES_PER_SOURCE:
            return
        yield row
