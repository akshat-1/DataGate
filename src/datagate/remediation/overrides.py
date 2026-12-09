"""Apply `datagate fix` outputs virtually during an audit: re-split and exclude samples by id; files are untouched."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from datagate.connectors.layout import canonical_split, order_splits
from datagate.core.errors import UsageError
from datagate.core.records import SampleChunk

MANIFEST_COLUMNS = ("sample_id", "original_split", "new_split", "reason")


@dataclass
class SplitOverrides:
    new_split: dict[str, str] = field(default_factory=dict)  # sample id -> new split; "" drops the sample
    exclude: set[str] = field(default_factory=set)
    digest: str = ""
    moved: int = 0
    dropped: int = 0

    @classmethod
    def load(cls, manifest: str | None, exclude: str | None) -> SplitOverrides | None:
        if not manifest and not exclude:
            return None
        out = cls()
        h = hashlib.sha256()
        if manifest:
            path = Path(manifest).expanduser()
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise UsageError(f"cannot read split manifest {path}: {exc.strerror or exc}") from exc
            h.update(raw)
            reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
            if not reader.fieldnames or not {"sample_id", "new_split"} <= set(reader.fieldnames):
                raise UsageError(f"{path} is not a splits manifest (needs sample_id,new_split columns)",
                                 hint="generate one with `datagate fix`")
            for row in reader:
                sid = row["sample_id"]
                target = (row.get("new_split") or "").strip()
                out.new_split[sid] = canonical_split(target) if target else ""
        if exclude:
            path = Path(exclude).expanduser()
            try:
                raw = path.read_bytes()
                data = json.loads(raw)
            except (OSError, json.JSONDecodeError) as exc:
                raise UsageError(f"cannot read exclusion list {path}: {exc}") from exc
            h.update(raw)
            ids = data.get("exclude", []) if isinstance(data, dict) else data
            if not isinstance(ids, list):
                raise UsageError(f"{path}: expected a JSON list of sample ids or {{\"exclude\": [...]}}")
            out.exclude = {str(i) for i in ids}
        out.digest = h.hexdigest()[:16]
        return out

    def apply(self, chunks: Iterator[SampleChunk]) -> Iterator[SampleChunk]:
        for chunk in chunks:
            groups: dict[str, list[int]] = {}
            for i, sid in enumerate(chunk.sample_ids):
                target = "" if sid in self.exclude else self.new_split.get(sid, chunk.split)
                if not target:
                    self.dropped += 1
                    continue
                if target != chunk.split:
                    self.moved += 1
                groups.setdefault(target, []).append(i)
            if list(groups) == [chunk.split] and len(groups[chunk.split]) == len(chunk):
                yield chunk
                continue
            for split in order_splits(list(groups)):
                yield chunk.select(groups[split], split)

    def note(self) -> str:
        return (f"virtual fixes applied (files untouched): {self.moved} sample(s) moved to another split, "
                f"{self.dropped} excluded")
