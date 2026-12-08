"""Label distribution checks: imbalance, labels unseen in training, missing eval classes, label shift."""

from __future__ import annotations

import math
from collections import Counter

from datagate.checks.base import AuditContext, Detector
from datagate.connectors.layout import order_splits
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import SampleChunk

MAX_CLASSES = 1000


def chi2_sf(x: float, dof: int) -> float:
    """Upper tail of the chi-square distribution (Wilson-Hilferty approximation; fine for reporting)."""
    if dof <= 0:
        return 1.0
    if x <= 0:
        return 1.0
    z = ((x / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


def looks_categorical(counts: Counter[str], n: int, saw_fraction: bool) -> bool:
    k = len(counts)
    if k < 2 or k > MAX_CLASSES:
        return False
    if saw_fraction and k > 20:
        return False  # continuous regression target
    return not (k > 50 and k > 0.05 * n)


class LabelDistributionDetector(Detector):
    group = "distribution"
    rules = ("CLASS_IMBALANCE", "UNSEEN_EVAL_LABEL", "MISSING_EVAL_LABEL", "LABEL_SHIFT")

    def __init__(self, *, imbalance_ratio: float, shift_warn: float, shift_high: float, min_eval: int) -> None:
        self.imbalance_ratio = imbalance_ratio
        self.shift_warn = shift_warn
        self.shift_high = shift_high
        self.min_eval = int(min_eval)
        self.counts: dict[str, Counter[str]] = {}
        self.examples: dict[tuple[str, str], str] = {}
        self.overflow = False
        self.saw_fraction = False
        self.label_col: str | None = None

    def observe(self, chunk: SampleChunk) -> None:
        if chunk.labels is None:
            return
        self.label_col = self.label_col or chunk.roles.label
        c = self.counts.setdefault(chunk.split, Counter())
        for sid, v in zip(chunk.sample_ids, chunk.labels, strict=True):
            if v is None or (isinstance(v, float) and v != v):
                continue
            if isinstance(v, float) and not v.is_integer():
                self.saw_fraction = True
            key = str(v)
            if key not in c and len(c) >= 10 * MAX_CLASSES:
                self.overflow = True
                continue
            c[key] += 1
            self.examples.setdefault((chunk.split, key), sid)

    def finalize(self, ctx: AuditContext) -> list[Finding]:
        if not self.counts or self.overflow:
            return []
        order = order_splits(list(self.counts))
        ref = order[0]
        ref_counts = self.counts[ref]
        n_ref = sum(ref_counts.values())
        if not looks_categorical(ref_counts, n_ref, self.saw_fraction):
            return []
        out: list[Finding] = []
        col = self.label_col if self.label_col and not self.label_col.startswith("<") else None
        out += self._imbalance(ref, ref_counts, col)
        ref_share = {k: v / n_ref for k, v in ref_counts.items()}
        for ev_split in order[1:]:
            ev_counts = self.counts[ev_split]
            n_ev = sum(ev_counts.values())
            if n_ev == 0:
                continue
            unseen = sorted(set(ev_counts) - set(ref_counts), key=lambda k: (-ev_counts[k], k))
            if unseen:
                affected = sum(ev_counts[k] for k in unseen)
                out.append(make_finding(
                    "UNSEEN_EVAL_LABEL",
                    f"{len(unseen)} label value(s) occur in {ev_split} but never in {ref}: "
                    + ", ".join(repr(k) for k in unseen[:5]) + ("..." if len(unseen) > 5 else ""),
                    affected_count=affected, total=n_ev, scope=Scope(splits=(ref, ev_split), column=col),
                    evidence=[Evidence(sample_id=self.examples[(ev_split, k)], split=ev_split,
                                       detail=f"label {k!r} ({ev_counts[k]} samples)") for k in unseen],
                    details={"unseen_labels": {k: ev_counts[k] for k in unseen[:100]}},
                    max_evidence=ctx.max_evidence,
                ))
            if n_ev >= self.min_eval:
                missing = sorted((k for k in ref_counts if k not in ev_counts and ref_share[k] * n_ev >= 5),
                                 key=lambda k: (-ref_counts[k], k))
                if missing:
                    out.append(make_finding(
                        "MISSING_EVAL_LABEL",
                        f"{len(missing)} {ref} class(es) never appear in {ev_split} although ~"
                        f"{max(ref_share[k] for k in missing) * n_ev:.0f}+ samples were expected: "
                        + ", ".join(repr(k) for k in missing[:5]) + ("..." if len(missing) > 5 else ""),
                        affected_count=sum(ref_counts[k] for k in missing), total=n_ref,
                        scope=Scope(splits=(ref, ev_split), column=col),
                        evidence=[Evidence(sample_id=self.examples[(ref, k)], split=ref,
                                           detail=f"label {k!r}: {ref_counts[k]} in {ref}, 0 in {ev_split}")
                                  for k in missing],
                        details={"missing_labels": {k: ref_counts[k] for k in missing[:100]}},
                        max_evidence=ctx.max_evidence,
                    ))
                out += self._shift(ref, ev_split, ref_counts, ev_counts, col)
        return out

    def _imbalance(self, split: str, counts: Counter[str], col: str | None) -> list[Finding]:
        (top, n_top), (low, n_low) = counts.most_common(1)[0], min(counts.items(), key=lambda kv: (kv[1], kv[0]))
        ratio = n_top / max(1, n_low)
        if ratio < self.imbalance_ratio:
            return []
        sev = Severity.HIGH if ratio >= 5 * self.imbalance_ratio else Severity.WARN
        n = sum(counts.values())
        return [make_finding(
            "CLASS_IMBALANCE",
            f"class {top!r} has {n_top} samples vs {n_low} for {low!r} in {split} (ratio {ratio:.0f}:1)",
            affected_count=n_low, total=n, severity=sev, scope=Scope(splits=(split,), column=col),
            evidence=[Evidence(sample_id=self.examples[(split, low)], split=split, detail=f"rarest class {low!r}")],
            details={"ratio": round(ratio, 2), "threshold": self.imbalance_ratio,
                     "class_counts": dict(counts.most_common(50))},
        )]

    def _shift(self, ref: str, ev_split: str, a: Counter[str], b: Counter[str], col: str | None) -> list[Finding]:
        na, nb = sum(a.values()), sum(b.values())
        keys = sorted(set(a) | set(b))
        tvd = 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)
        if tvd < self.shift_warn:
            return []
        chi2 = 0.0
        for k in keys:
            tot = a[k] + b[k]
            for obs, n in ((a[k], na), (b[k], nb)):
                exp = tot * n / (na + nb)
                if exp > 0:
                    chi2 += (obs - exp) ** 2 / exp
        p = chi2_sf(chi2, len(keys) - 1)
        if p > 0.01:
            return []
        sev = Severity.HIGH if tvd >= self.shift_high else Severity.WARN
        moved = sorted(keys, key=lambda k: -abs(a[k] / na - b[k] / nb))[:5]
        return [make_finding(
            "LABEL_SHIFT",
            f"label distribution of {ev_split} differs from {ref} (total variation {tvd:.2f}; "
            + ", ".join(f"{k!r} {a[k] / na:.0%}->{b[k] / nb:.0%}" for k in moved[:3]) + ")",
            affected_count=nb, total=nb, severity=sev, scope=Scope(splits=(ref, ev_split), column=col),
            details={"total_variation": round(tvd, 4), "chi2": round(chi2, 2), "dof": len(keys) - 1,
                     "p_value_approx": float(f"{p:.3g}"),
                     "shares": {k: [round(a[k] / na, 4), round(b[k] / nb, 4)] for k in moved}},
        )]
