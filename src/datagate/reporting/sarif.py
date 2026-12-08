"""SARIF 2.1.0 output so findings show up in code-scanning UIs and CI annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from datagate import __version__
from datagate.core.models import AuditReport, Finding, Severity
from datagate.core.rules import RULES

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
_LEVEL = {Severity.CRITICAL: "error", Severity.HIGH: "error", Severity.WARN: "warning", Severity.INFO: "note"}


def _uri(value: str) -> str:
    value = value.split("!", 1)[0]
    return quote(value.replace("\\", "/"), safe="/:._-~")


def _locations(f: Finding, target: str) -> list[dict[str, Any]]:
    if f.locations:
        return [{"physicalLocation": {
            "artifactLocation": {"uri": _uri(loc.file)},
            "region": {"startLine": max(loc.line, 1), "startColumn": max(loc.col, 0) + 1,
                       **({"snippet": {"text": loc.snippet}} if loc.snippet else {})},
        }} for loc in f.locations]
    ev = f.evidence_samples[0] if f.evidence_samples else None
    uri = (ev.path if ev and ev.path else None) or f.scope.file or target
    return [{"physicalLocation": {"artifactLocation": {"uri": _uri(uri)}}}]


def to_sarif(report: AuditReport) -> dict[str, Any]:
    codes = sorted({f.rule_code for f in report.findings})
    index = {c: i for i, c in enumerate(codes)}
    rules = []
    for code in codes:
        r = RULES[code]
        rules.append({
            "id": code,
            "name": "".join(p.capitalize() for p in code.split("_")),
            "shortDescription": {"text": r.title},
            "fullDescription": {"text": r.description},
            "help": {"text": r.fix},
            "defaultConfiguration": {"level": _LEVEL[r.severity]},
            "properties": {"category": r.category.value, "default_severity": r.severity.value},
        })
    results = []
    for f in report.findings:
        results.append({
            "ruleId": f.rule_code,
            "ruleIndex": index[f.rule_code],
            "level": _LEVEL[f.severity],
            "message": {"text": f"{f.summary}. Fix: {f.recommended_fix}"},
            "locations": _locations(f, report.target),
            "partialFingerprints": {"datagateFindingId/v1": f.finding_id},
            "properties": {
                "severity": f.severity.value,
                "category": f.category.value,
                "confidence_basis": f.confidence_basis.value,
                "affected_count": f.affected_count,
                "affected_ratio": f.affected_ratio,
            },
        })
    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "DataGate", "version": __version__, "rules": rules}},
            "results": results,
            "properties": {"target": report.target, "coverage_badge": report.coverage_badge.value},
        }],
    }


def write_sarif(report: AuditReport, path: Path) -> None:
    path.write_text(json.dumps(to_sarif(report), indent=2) + "\n", encoding="utf-8")
