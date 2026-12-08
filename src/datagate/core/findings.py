"""Helpers for building, overriding and ordering findings deterministically."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from datagate.core.determinism import hex_id, natural_key
from datagate.core.models import (
    CodeLocation,
    ConfidenceBasis,
    Evidence,
    Finding,
    Scope,
    Severity,
)
from datagate.core.rules import spec

DEFAULT_MAX_EVIDENCE = 20


def make_finding(
    rule_code: str,
    summary: str,
    *,
    affected_count: int,
    total: int | None = None,
    evidence: Iterable[Evidence] = (),
    scope: Scope | None = None,
    severity: Severity | None = None,
    details: dict[str, Any] | None = None,
    locations: Sequence[CodeLocation] = (),
    fix: str | None = None,
    confidence: ConfidenceBasis = ConfidenceBasis.EXACT_OBSERVED,
    max_evidence: int = DEFAULT_MAX_EVIDENCE,
) -> Finding:
    rule = spec(rule_code)
    scope = scope or Scope()
    ev = sorted(evidence, key=lambda e: (e.split or "", natural_key(e.sample_id), e.detail or ""))
    ev_keys = [f"{e.split}:{e.sample_id}" for e in ev[:max_evidence]]
    return Finding(
        finding_id=hex_id(rule_code, scope.key(), *ev_keys),
        rule_code=rule_code,
        category=rule.category,
        severity=severity or rule.severity,
        confidence_basis=confidence,
        summary=summary,
        affected_count=affected_count,
        affected_ratio=(round(affected_count / total, 6) if total else None),
        evidence_samples=tuple(ev[:max_evidence]),
        recommended_fix=fix or rule.fix,
        scope=scope,
        details=details or {},
        locations=tuple(locations),
    )


def sort_findings(findings: Iterable[Finding]) -> list[Finding]:
    return sorted(
        findings,
        key=lambda f: (-f.severity.rank, f.category.value, f.rule_code, f.scope.key(), f.finding_id),
    )
