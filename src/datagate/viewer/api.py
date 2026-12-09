"""Read-only index over a report's JSON for the viewer API (no I/O besides what the server passes in)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from datagate.viewer import server_paths

SEV_RANK = {"CRITICAL": 3, "HIGH": 2, "WARN": 1, "INFO": 0}
PAIR_RULES_HINT = "related_sample_id"


class ReportIndex:
    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        self.target = str(report.get("target", ""))
        self.findings: list[dict[str, Any]] = list(report.get("findings") or [])
        self.by_id = {f["finding_id"]: f for f in self.findings if "finding_id" in f}
        self._paths: dict[str, str] = {}
        self._known: set[str] = set()
        for f in self.findings:
            for ev in f.get("evidence_samples") or []:
                for key in ("sample_id", "related_sample_id"):
                    sid = ev.get(key)
                    if sid:
                        self._known.add(sid)
                if ev.get("sample_id") and ev.get("path"):
                    self._paths[ev["sample_id"]] = ev["path"]
        for row in self._suspect_rows():
            if row.get("sample_id"):
                self._known.add(str(row["sample_id"]))

    # ---- lookups ----------------------------------------------------------------------------------
    def known_ids(self) -> set[str]:
        return self._known

    def media_relpath(self, sid: str) -> str | None:
        """Relative file path for a known sample id that names a media file (never absolute / '..')."""
        if sid not in self._known:
            return None
        rel = self._paths.get(sid, sid)
        return server_paths.safe_relpath(rel)

    def finding(self, fid: str) -> dict[str, Any] | None:
        return self.by_id.get(fid)

    def _suspect_rows(self) -> list[dict[str, Any]]:
        f = next((f for f in self.findings if f.get("rule_code") == "SUSPECTED_LABEL_ERROR"), None)
        return list((f or {}).get("details", {}).get("suspects") or [])

    # ---- API payloads -----------------------------------------------------------------------------
    def overview(self, has_dataset: bool) -> dict[str, Any]:
        brief = []
        for f in self.findings:
            ev = f.get("evidence_samples") or []
            brief.append({
                "finding_id": f.get("finding_id"), "rule_code": f.get("rule_code"), "category": f.get("category"),
                "severity": f.get("severity"), "summary": f.get("summary"), "confidence": f.get("confidence_basis"),
                "affected_count": f.get("affected_count"), "affected_ratio": f.get("affected_ratio"),
                "recommended_fix": f.get("recommended_fix"), "n_evidence": len(ev),
                "pairs": sum(1 for e in ev if e.get(PAIR_RULES_HINT)),
                "locations": f.get("locations") or [],
            })
        ds = self.report.get("dataset") or {}
        return {"target": self.target, "coverage_badge": self.report.get("coverage_badge"),
                "generated_at": self.report.get("generated_at"), "tool_version": self.report.get("tool_version"),
                "counts_by_severity": self.report.get("counts_by_severity") or {},
                "dataset": {"modality": ds.get("modality"), "total_samples": ds.get("total_samples"),
                            "splits": [{"name": s.get("name"), "samples": s.get("samples"),
                                        "label_counts": s.get("label_counts") or {}} for s in ds.get("splits") or []]},
                "has_dataset": has_dataset, "suspects": len(self._suspect_rows()), "findings": brief}

    def _side(self, sid: str | None, split: str | None, thumb: str | None,
              media_kind: Callable[[str], str | None]) -> dict[str, Any] | None:
        if not sid:
            return None
        kind = media_kind(sid)
        media = f"/api/media?sid={quote(sid, safe='')}" if kind else None
        return {"sample_id": sid, "split": split, "media_url": media, "thumbnail": thumb,
                "is_text_file": kind == "text"}

    def pair(self, fid: str, i: int, media_kind: Callable[[str], str | None]) -> dict[str, Any] | None:
        f = self.by_id.get(fid)
        ev = (f or {}).get("evidence_samples") or []
        if f is None or not 0 <= i < len(ev):
            return None
        e = ev[i]
        return {"finding_id": fid, "rule_code": f.get("rule_code"), "index": i, "total": len(ev),
                "detail": e.get("detail"),
                "sample": self._side(e.get("sample_id"), e.get("split"), e.get("thumbnail"), media_kind),
                "related": self._side(e.get("related_sample_id"), e.get("related_split"),
                                      e.get("related_thumbnail"), media_kind)}

    def suspects(self) -> dict[str, Any]:
        f = next((f for f in self.findings if f.get("rule_code") == "SUSPECTED_LABEL_ERROR"), None)
        return {"finding_id": (f or {}).get("finding_id"), "suspects": self._suspect_rows(),
                "classes": ((f or {}).get("details") or {}).get("classes")}
