"""Link data/runtime findings to the code that causes them (e.g. a group leak to the split call)."""

from __future__ import annotations

from typing import Any

from datagate.checks.code_static.engine import CodeAnalysis
from datagate.checks.code_static.roles import Role
from datagate.core.models import CodeLocation, Finding

MAX_LINKS = 3
DUP_RULES = {"EXACT_DUP_CROSS_SPLIT", "NEAR_DUP_IMAGE_CROSS_SPLIT", "NEAR_DUP_TEXT_CROSS_SPLIT",
             "TABULAR_ROW_DUP_CROSS_SPLIT"}


def _split_sites(analysis: CodeAnalysis, *, shuffled_only: bool = False) -> list[CodeLocation]:
    out = []
    for facts in analysis.facts:
        for line, col, info in facts.split_calls:
            if shuffled_only and info.get("shuffle") is False:
                continue
            out.append(CodeLocation(file=facts.path, line=line, col=col, snippet=facts.snippet(line)))
    return out[:MAX_LINKS]


def _normalize_sites(analysis: CodeAnalysis) -> list[CodeLocation]:
    eval_sites, all_sites = [], []
    for facts in analysis.facts:
        for line, col, role in facts.normalize_calls:
            loc = CodeLocation(file=facts.path, line=line, col=col, snippet=facts.snippet(line))
            all_sites.append(loc)
            if role == Role.EVAL:
                eval_sites.append(loc)
    return (eval_sites or all_sites)[:MAX_LINKS]


def _where(locs: list[CodeLocation]) -> str:
    return ", ".join(f"{loc.file}:{loc.line}" for loc in locs)


def _link(f: Finding, locs: list[CodeLocation], fix: str) -> Finding:
    details: dict[str, Any] = {**f.details, "linked_code": [f"{loc.file}:{loc.line}" for loc in locs]}
    return f.model_copy(update={"locations": tuple([*f.locations, *locs]), "recommended_fix": fix,
                                "details": details})


def correlate(findings: list[Finding], analysis: CodeAnalysis | None) -> list[Finding]:
    if analysis is None or not analysis.facts:
        return findings
    splits = _split_sites(analysis)
    shuffled = _split_sites(analysis, shuffled_only=True)
    norms = _normalize_sites(analysis)
    out: list[Finding] = []
    for f in findings:
        if f.rule_code == "GROUP_OVERLAP" and splits:
            col = f.scope.column or "the group column"
            f = _link(f, splits, f"Split by group instead of row: replace train_test_split at {_where(splits)} with "
                                 f"GroupShuffleSplit(...).split(X, y, groups=df[{col!r}]) (or GroupKFold).")
        elif f.rule_code in DUP_RULES and splits:
            f = _link(f, splits, f"Deduplicate (or cluster near-duplicates) before the split at {_where(splits)}, then "
                                 "split by cluster so copies cannot land in different splits.")
        elif f.rule_code == "TEMPORAL_OVERLAP" and shuffled:
            f = _link(f, shuffled, f"The split at {_where(shuffled)} shuffles rows; use a chronological cut or "
                                   "TimeSeriesSplit so every evaluation timestamp follows the training period.")
        elif f.rule_code == "PROBE_DOUBLE_NORMALIZED" and norms:
            f = _link(f, norms, f"Normalize is applied twice for evaluation data; check {_where(norms)} and remove the "
                                "duplicate (often a Normalize in both the dataset and the transform pipeline).")
        out.append(f)
    return out
