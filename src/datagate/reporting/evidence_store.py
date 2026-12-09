"""On-disk evidence previews (`audit --save-evidence DIR`), mainly for remote datasets.

Remote payloads are streamed once and dropped, so a later viewer cannot show them. While the scan runs, the
spool writes a small preview of every sample it sees (a JPEG of at most 256 px from the pixels the feature
extractor already decoded, or the first characters of a text / table row) into `DIR/.spool/`, until a
byte cap is reached. After the audit only the previews of samples that appear as evidence in a finding are
kept, under `DIR/media/`, with `DIR/index.json` mapping sample ids to files. Nothing is downloaded twice.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from datagate.checks.base import AuditContext, Detector
from datagate.core.determinism import h64
from datagate.core.models import AuditReport, Finding
from datagate.core.records import SampleChunk

INDEX = "index.json"
MEDIA = "media"
SPOOL = ".spool"
DEFAULT_MAX_MB = 256


class EvidenceSpool(Detector):
    group = "evidence"
    rules = ()

    def __init__(self, out_dir: str | Path, *, max_mb: float = DEFAULT_MAX_MB, image_side: int = 256,
                 text_chars: int = 4000) -> None:
        self.out_dir = Path(out_dir)
        self.spool = self.out_dir / SPOOL
        self.max_bytes = int(max_mb * 1024 * 1024)
        self.image_side = image_side
        self.text_chars = text_chars
        self.bytes = 0
        self.full = False
        self.files: dict[str, tuple[str, str, str]] = {}  # sample_id -> (split, kind, spool file name)
        self.samples_seen = 0

    # ---- detector protocol --------------------------------------------------------------------------
    def wants(self, split: str, sample_id: str) -> bool:
        """Feature-extractor predicate: keep decoded pixels for previews while under the byte cap."""
        return not self.full

    def observe(self, chunk: SampleChunk) -> None:
        self.samples_seen += len(chunk)
        if self.full:
            return
        self.spool.mkdir(parents=True, exist_ok=True)
        images = chunk.features.get("image")
        rows: list[dict[str, Any]] | None = None
        for i, sid in enumerate(chunk.sample_ids):
            if self.full:
                return
            key = f"{h64(chunk.split + chr(0) + sid):016x}"
            info = images[i] if images is not None else None
            pixels = getattr(info, "pixels", None)
            if pixels is not None:
                self._write_image(sid, chunk.split, key, pixels)
                continue
            text = chunk.texts[i] if chunk.texts is not None else None
            if text:
                self._write_text(sid, chunk.split, key, "text", text[: self.text_chars], ".txt")
                continue
            if chunk.table is not None and chunk.table.num_rows == len(chunk):
                if rows is None:
                    rows = chunk.table.to_pylist()
                row = {k: _short(v) for k, v in rows[i].items() if v is not None}
                self._write_text(sid, chunk.split, key, "row", json.dumps(row, ensure_ascii=False, default=str,
                                                                      indent=1)[: self.text_chars], ".json")

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        return []

    # ---- writing ----------------------------------------------------------------------------------
    def _account(self, n: int) -> None:
        self.bytes += n
        if self.bytes >= self.max_bytes:
            self.full = True

    def _write_image(self, sid: str, split: str, key: str, pixels: Any) -> None:
        im = pixels.copy()
        im.thumbnail((self.image_side, self.image_side))
        name = key + ".jpg"
        path = self.spool / name
        im.convert("RGB").save(path, "JPEG", quality=80)
        self.files[sid] = (split, "image", name)
        self._account(path.stat().st_size)

    def _write_text(self, sid: str, split: str, key: str, kind: str, text: str, ext: str) -> None:
        name = key + ext
        data = text.encode("utf-8", errors="replace")
        (self.spool / name).write_bytes(data)
        self.files[sid] = (split, kind, name)
        self._account(len(data))

    # ---- export ------------------------------------------------------------------------------------
    def export(self, report: AuditReport) -> dict[str, Any]:
        """Keep previews for evidence samples only; write index.json; remove the spool."""
        wanted: set[str] = set()
        for f in report.findings:
            for ev in f.evidence_samples:
                wanted.add(ev.sample_id)
                if ev.related_sample_id:
                    wanted.add(ev.related_sample_id)
        media = self.out_dir / MEDIA
        media.mkdir(parents=True, exist_ok=True)
        samples: dict[str, dict[str, str]] = {}
        for sid in sorted(wanted):
            hit = self.files.get(sid)
            if hit is None:
                continue
            split, kind, name = hit
            src = self.spool / name
            if src.exists():
                os.replace(src, media / name)
                samples[sid] = {"split": split, "kind": kind, "file": f"{MEDIA}/{name}"}
        shutil.rmtree(self.spool, ignore_errors=True)
        missing = sorted(wanted - set(samples))
        index = {"generated_by": "datagate audit --save-evidence", "target": report.target,
                 "generated_at": report.generated_at, "samples": samples,
                 "missing": len(missing), "spool_full": self.full, "samples_seen": self.samples_seen}
        (self.out_dir / INDEX).write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
        return index

    def discard(self) -> None:
        shutil.rmtree(self.spool, ignore_errors=True)


def _short(v: Any, cap: int = 200) -> Any:
    if isinstance(v, (bytes, bytearray)):
        return f"<{len(v)} bytes>"
    if isinstance(v, str) and len(v) > cap:
        return v[: cap - 3] + "..."
    if isinstance(v, dict) and ("bytes" in v or "path" in v):  # HF Image struct
        return {"path": v.get("path"), "bytes": f"<{len(v.get('bytes') or b'')} bytes>"}
    return v


def load_index(directory: str | Path) -> dict[str, Any] | None:
    path = Path(directory) / INDEX
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("samples"), dict) else None
