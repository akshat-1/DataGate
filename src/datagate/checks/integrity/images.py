"""Image integrity: corrupt/truncated files, decompression bombs, mixed modes, aspect ratio, tiny images."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import PurePosixPath

from datagate.checks.base import AuditContext, Detector, EvidenceBag
from datagate.core.features import ImageInfo
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import SampleChunk

_EXT_FOR_FORMAT = {
    "JPEG": {".jpg", ".jpeg", ".jpe", ".jfif"}, "PNG": {".png"}, "GIF": {".gif"}, "BMP": {".bmp"},
    "WEBP": {".webp"}, "TIFF": {".tif", ".tiff"}, "MPO": {".jpg", ".jpeg"},
}


class ImageDetector(Detector):
    group = "integrity"
    rules = ("CORRUPT_IMAGE", "IMAGE_DECOMPRESSION_BOMB", "MIXED_IMAGE_MODES", "EXTREME_ASPECT_RATIO",
             "TINY_IMAGE", "EXT_FORMAT_MISMATCH", "IMAGE_SHAPE_DRIFT")

    def __init__(self, aspect_limit: float, tiny_px: int) -> None:
        self.aspect_limit = aspect_limit
        self.tiny_px = tiny_px
        self.bags = {r: EvidenceBag() for r in self.rules}
        self.modes: Counter[str] = Counter()
        self.modes_by_split: dict[str, Counter[str]] = defaultdict(Counter)
        self.modes_by_label: dict[str, Counter[str]] = defaultdict(Counter)
        self.mode_samples: dict[str, EvidenceBag] = defaultdict(lambda: EvidenceBag(30))
        self.seen = 0

    def observe(self, chunk: SampleChunk) -> None:
        infos: list[ImageInfo] | None = chunk.features.get("image")
        if not infos:
            return
        for i, info in enumerate(infos):
            sid = chunk.sample_ids[i]
            self.seen += 1
            if info.zero_byte:
                continue  # reported as ZERO_BYTE_FILE
            if info.bomb:
                self.bags["IMAGE_DECOMPRESSION_BOMB"].add(sid, chunk.split, info.error)
                continue
            if not info.ok:
                self.bags["CORRUPT_IMAGE"].add(sid, chunk.split, info.error)
                continue
            mode = info.mode or "?"
            self.modes[mode] += 1
            self.modes_by_split[chunk.split][mode] += 1
            label = chunk.labels[i] if chunk.labels is not None else None
            if label is not None:
                self.modes_by_label[str(label)][mode] += 1
            self.mode_samples[mode].add(sid, chunk.split, f"mode={mode}")
            w, h = info.width or 0, info.height or 0
            if w and h:
                ratio = max(w / h, h / w)
                if ratio > self.aspect_limit:
                    self.bags["EXTREME_ASPECT_RATIO"].add(sid, chunk.split, f"{w}x{h} (ratio {ratio:.1f})")
                if min(w, h) < self.tiny_px:
                    self.bags["TINY_IMAGE"].add(sid, chunk.split, f"{w}x{h}")
            ext = PurePosixPath(sid.split("!")[-1]).suffix.lower()
            expected = _EXT_FOR_FORMAT.get(info.format or "")
            if ext and expected and ext not in expected:
                self.bags["EXT_FORMAT_MISMATCH"].add(sid, chunk.split, f"extension {ext} but content is {info.format}")

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        out: list[Finding] = []
        total = self.seen or None
        simple = {
            "CORRUPT_IMAGE": "{n} image(s) fail to decode or are truncated",
            "IMAGE_DECOMPRESSION_BOMB": "{n} image(s) exceed the pixel safety limit",
            "EXTREME_ASPECT_RATIO": f"{{n}} image(s) have an aspect ratio above {self.aspect_limit:g}:1",
            "TINY_IMAGE": f"{{n}} image(s) are smaller than {self.tiny_px}px on a side",
            "EXT_FORMAT_MISMATCH": "{n} image(s) have an extension that does not match their format",
        }
        for code, template in simple.items():
            bag = self.bags[code]
            if bag.count:
                out.append(make_finding(code, template.format(n=bag.count), affected_count=bag.count, total=total,
                                        evidence=_ev(bag), scope=Scope(splits=tuple(sorted(bag.splits))),
                                        max_evidence=ctx.max_evidence))
        if len(self.modes) > 1:
            dominant = max(sorted(self.modes), key=lambda m: self.modes[m])
            minority = {m: c for m, c in self.modes.items() if m != dominant}
            n = sum(minority.values())
            ev = [e for m in sorted(minority) for e in _ev(self.mode_samples[m])]
            sev = Severity.WARN
            out.append(make_finding(
                "MIXED_IMAGE_MODES",
                f"{n} image(s) are not in the dominant mode {dominant} "
                f"({', '.join(f'{m}: {c}' for m, c in sorted(self.modes.items()))})",
                affected_count=n, total=total, evidence=ev, severity=sev, max_evidence=ctx.max_evidence,
                details={"modes": dict(sorted(self.modes.items())),
                         "modes_by_split": {s: dict(sorted(c.items())) for s, c in sorted(self.modes_by_split.items())},
                         "modes_by_label": {k: dict(sorted(c.items())) for k, c in sorted(self.modes_by_label.items())}},
            ))
        if len(self.modes_by_split) > 1:
            dom = {s: max(sorted(c), key=lambda m: c[m]) for s, c in self.modes_by_split.items() if c}
            if len(set(dom.values())) > 1:
                out.append(make_finding(
                    "IMAGE_SHAPE_DRIFT",
                    "dominant image mode differs between splits: "
                    + ", ".join(f"{s}={m}" for s, m in sorted(dom.items())),
                    affected_count=len(dom), scope=Scope(splits=tuple(sorted(dom))), details={"dominant": dom},
                ))
        return out


def _ev(bag: EvidenceBag) -> list[Evidence]:
    return [Evidence(sample_id=sid, split=split, path=sid, detail=detail) for sid, split, detail in bag.items]
