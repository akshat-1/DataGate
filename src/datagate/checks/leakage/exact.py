"""Exact duplicates within / across splits and identical samples with conflicting labels."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from datagate.checks.base import AuditContext, Detector
from datagate.checks.leakage.common import pair_evidence
from datagate.checks.leakage.store import NO_LABEL, FingerprintStore
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import Modality


def chance_explains(observed: int, expected: float | None) -> bool:
    """Observed identical-row pairs are within what independent low-cardinality columns produce by chance."""
    return expected is not None and expected >= 0.5 and observed <= 2 * expected + 3 * math.sqrt(expected)


class ExactDuplicateDetector(Detector):
    group = "exact_dups"
    rules = ("EXACT_DUP_WITHIN_SPLIT", "EXACT_DUP_CROSS_SPLIT", "CONFLICTING_LABEL_DUP", "REPEATED_SHORT_TEXT",
             "TABULAR_ROW_DUP_CROSS_SPLIT")

    def __init__(self, store: FingerprintStore, *, thumbnails: bool = True) -> None:
        self.store = store
        self.thumbnails = thumbnails

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        st = self.store
        if st.size == 0:
            return []
        valid = st.valid.view()
        idx = np.nonzero(valid)[0]
        if len(idx) < 2:
            return []
        keys = st.content.view()[idx]
        order = np.argsort(keys, kind="stable")
        idx, keys = idx[order], keys[order]
        brk = np.nonzero(np.diff(keys))[0] + 1
        starts = np.concatenate(([0], brk))
        ends = np.concatenate((brk, [len(keys)]))
        dup = (ends - starts) > 1
        starts, ends = starts[dup], ends[dup]

        split = st.split.view()
        label = st.label.view()
        short = st.short.view()
        rank = {code: r for r, code in enumerate(st.ordered_split_codes())}
        cap = ctx.max_evidence
        thumbs = self.thumbnails

        within_extra = 0
        within_ev: list[Evidence] = []
        within_splits: Counter[str] = Counter()
        cross_affected = 0
        cross_ev: list[Evidence] = []
        cross_pairs: Counter[str] = Counter()
        conflict_affected = 0
        conflict_clusters = 0
        conflict_ev: list[Evidence] = []
        short_affected = 0
        short_clusters = 0
        short_ev: list[Evidence] = []
        is_text = st.modality == Modality.TEXT
        within_pairs: Counter[int] = Counter()
        cross_pair_n: Counter[tuple[int, int]] = Counter()
        conflict_spans: list[tuple[set[int], set[tuple[int, int]]]] = []

        for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
            members = idx[s:e]
            # stable member order: split rank, then scan order
            members = members[np.lexsort((members, np.array([rank[int(split[m])] for m in members])))]
            if is_text and bool(short[members].all()):
                short_clusters += 1
                short_affected += len(members)
                if len(short_ev) < cap:
                    short_ev.append(pair_evidence(st, int(members[0]), int(members[1]),
                                                  f"repeated {len(members)}x", False))
                continue
            per_split = Counter(int(split[m]) for m in members.tolist())
            codes = sorted(per_split)
            for sc in codes:
                within_pairs[sc] += per_split[sc] * (per_split[sc] - 1) // 2
            span = {(a, b) for i, a in enumerate(codes) for b in codes[i + 1:]}
            for a, b in span:
                cross_pair_n[(a, b)] += per_split[a] * per_split[b]
            first_by_split: dict[int, int] = {}
            for m in members.tolist():
                sc = int(split[m])
                if sc in first_by_split:
                    within_extra += 1
                    within_splits[st.split_names[sc]] += 1
                    if len(within_ev) < cap:
                        within_ev.append(pair_evidence(st, first_by_split[sc], m, None, thumbs))
                else:
                    first_by_split[sc] = m
            if len(first_by_split) > 1:
                anchor = int(members[0])
                anchor_split = int(split[anchor])
                for m in members.tolist():
                    if int(split[m]) != anchor_split:
                        cross_affected += 1
                        cross_pairs[f"{st.split_names[anchor_split]}<->{st.split_names[int(split[m])]}"] += 1
                        if len(cross_ev) < cap:
                            cross_ev.append(pair_evidence(st, anchor, m, None, thumbs))
            labs = {int(label[m]) for m in members.tolist()} - {NO_LABEL}
            if len(labs) > 1:
                conflict_clusters += 1
                conflict_spans.append(({sc for sc in codes if per_split[sc] > 1}, span))
                conflict_affected += len(members)
                if len(conflict_ev) < cap:
                    a = int(members[0])
                    b = next(int(m) for m in members.tolist() if int(label[m]) != int(label[a]) and
                             int(label[m]) != NO_LABEL)
                    conflict_ev.append(pair_evidence(
                        st, a, b, f"label {st.label_of(b)!r} vs {st.label_of(a)!r}", thumbs))

        n_valid = int(valid.sum())
        tabular = st.modality in (Modality.TABULAR, Modality.TIMESERIES)
        chance_within: dict[int, bool] = {}
        chance_cross: dict[tuple[int, int], bool] = {}
        expected_cross = observed_cross = 0.0
        if tabular:
            n_by_split = Counter(split[valid].tolist())
            for sc, obs in within_pairs.items():
                if obs:
                    exp = st.chance_pairs(sc, sc, n_by_split[sc], n_by_split[sc])
                    chance_within[sc] = chance_explains(obs, exp)
            for (a, b), obs in cross_pair_n.items():
                exp = st.chance_pairs(a, b, n_by_split[a], n_by_split[b])
                chance_cross[(a, b)] = chance_explains(obs, exp)
                expected_cross += exp or 0.0
                observed_cross += obs
        cross_by_chance = bool(chance_cross) and all(chance_cross.values())
        conflict_by_chance = tabular and bool(conflict_spans) and all(
            all(chance_within.get(sc, False) for sc in ws) and all(chance_cross.get(pr, False) for pr in cs)
            for ws, cs in conflict_spans)
        entropy_note = ("the feature columns have few distinct values, so identical rows are expected by chance "
                        "(independent-column estimate); severity lowered")
        unit = "rows" if tabular else "samples"
        out: list[Finding] = []
        if within_extra:
            out.append(make_finding(
                "EXACT_DUP_WITHIN_SPLIT",
                f"{within_extra} {unit} are exact copies of another {unit[:-1]} in the same split",
                affected_count=within_extra, total=n_valid, evidence=within_ev, max_evidence=cap,
                scope=Scope(splits=tuple(sorted(within_splits))),
                details={"extra_copies_by_split": dict(sorted(within_splits.items()))},
            ))
        if cross_affected:
            rule = "TABULAR_ROW_DUP_CROSS_SPLIT" if tabular else "EXACT_DUP_CROSS_SPLIT"
            details: dict[str, object] = {"by_split_pair": dict(sorted(cross_pairs.items()))}
            sev = None
            if tabular:
                details["feature_columns"] = list(st.row_feature_cols or ())
                if cross_by_chance:
                    sev = Severity.WARN
                    details["note"] = entropy_note
                    details["chance_pairs_expected"] = round(expected_cross, 1)
                    details["pairs_observed"] = int(observed_cross)
            eval_total = sum(v for k, v in ctx.split_counts.items() if k != _first_split(st))
            out.append(make_finding(
                rule,
                f"{cross_affected} {unit} appear in more than one split "
                f"({', '.join(f'{k}: {v}' for k, v in sorted(cross_pairs.items()))})",
                affected_count=cross_affected, total=eval_total or n_valid, evidence=cross_ev, max_evidence=cap,
                scope=Scope(splits=tuple(sorted({p for k in cross_pairs for p in k.split('<->')}))),
                severity=sev, details=details,
            ))
        if conflict_affected:
            out.append(make_finding(
                "CONFLICTING_LABEL_DUP",
                f"{conflict_clusters} groups of identical {unit} ({conflict_affected} {unit}) carry different labels",
                affected_count=conflict_affected, total=n_valid, evidence=conflict_ev, max_evidence=cap,
                severity=Severity.WARN if conflict_by_chance else None,
                details={"clusters": conflict_clusters, **({"note": entropy_note} if conflict_by_chance else {})},
            ))
        if short_affected:
            out.append(make_finding(
                "REPEATED_SHORT_TEXT",
                f"{short_clusters} short texts repeat across {short_affected} samples (e.g. template answers)",
                affected_count=short_affected, total=n_valid, evidence=short_ev, max_evidence=cap,
                details={"clusters": short_clusters, "short_chars": st.short_chars, "short_tokens": st.short_tokens},
            ))
        return out


def _first_split(st: FingerprintStore) -> str | None:
    codes = st.ordered_split_codes()
    return st.split_names[codes[0]] if codes else None
