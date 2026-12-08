"""Text sample integrity: empty text, replacement characters, mojibake, control characters."""

from __future__ import annotations

import re

from datagate.checks.base import AuditContext, Detector, EvidenceBag
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope
from datagate.core.records import SampleChunk

_MOJIBAKE = re.compile("[ÃÂ][\u0080-¿]|â€[\u0080-¿™œ\u009d˜]")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class TextDetector(Detector):
    group = "integrity"
    rules = ("EMPTY_TEXT", "REPLACEMENT_CHARS", "MOJIBAKE", "CONTROL_CHARS")

    def __init__(self) -> None:
        self.bags = {r: EvidenceBag() for r in self.rules}
        self.seen = 0

    def observe(self, chunk: SampleChunk) -> None:
        if chunk.texts is None:
            return
        for sid, text in zip(chunk.sample_ids, chunk.texts, strict=True):
            self.seen += 1
            if text is None or not text.strip():
                self.bags["EMPTY_TEXT"].add(sid, chunk.split, "null" if text is None else repr(text[:20]))
                continue
            if "�" in text:
                self.bags["REPLACEMENT_CHARS"].add(sid, chunk.split, _snippet(text, text.index("�")))
            m = _MOJIBAKE.search(text)
            if m:
                self.bags["MOJIBAKE"].add(sid, chunk.split, _snippet(text, m.start()))
            c = _CONTROL.search(text)
            if c:
                self.bags["CONTROL_CHARS"].add(sid, chunk.split, f"{c.group(0)!r} at offset {c.start()}")

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        templates = {
            "EMPTY_TEXT": "{n} text sample(s) are empty or whitespace-only",
            "REPLACEMENT_CHARS": "{n} text sample(s) contain U+FFFD replacement characters",
            "MOJIBAKE": "{n} text sample(s) contain probable mojibake",
            "CONTROL_CHARS": "{n} text sample(s) contain control characters",
        }
        out = []
        for code, tpl in templates.items():
            bag = self.bags[code]
            if bag.count:
                out.append(make_finding(
                    code, tpl.format(n=bag.count), affected_count=bag.count, total=self.seen or None,
                    evidence=[Evidence(sample_id=s, split=sp, detail=d) for s, sp, d in bag.items],
                    scope=Scope(splits=tuple(sorted(bag.splits))), max_evidence=ctx.max_evidence))
        return out


def _snippet(text: str, at: int, width: int = 30) -> str:
    start = max(0, at - width // 2)
    return text[start:start + width].replace("\n", " ")
