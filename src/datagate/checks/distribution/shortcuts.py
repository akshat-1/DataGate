"""Spurious shortcuts: non-semantic attributes (resolution, colour mode, file type, length, file names)
that almost perfectly predict the label, so a model can learn the attribute instead of the content."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

import numpy as np

from datagate.checks.base import AuditContext, Detector
from datagate.checks.distribution.labels import looks_categorical
from datagate.connectors.layout import GENERIC_DIRS, SPLIT_TOKENS, order_splits
from datagate.core.features import ImageInfo
from datagate.core.findings import make_finding
from datagate.core.models import Evidence, Finding, Scope, Severity
from datagate.core.records import SampleChunk

MAX_VALUES = 5_000
MAX_REPORTED_VALUES = 200
_DIGITS = re.compile(r"\d+")
_TOKEN = re.compile(r"[\w']+", re.UNICODE)

CATEGORICAL = {
    "resolution": "image resolution",
    "color_mode": "colour mode",
    "file_format": "encoded file format",
    "extension": "file extension",
    "filename_pattern": "file-name pattern",
    "subdirectory": "sub-directory",
    "uppercase_ratio": "share of upper-case characters",
    "leading_token": "first token of the text",
}
NUMERIC = {"file_size": ("file size", "bytes"), "text_length": ("text length", "chars")}


_LETTER = re.compile(r"[^\W\d_]")
_UPPER = re.compile(r"[A-Z\u00c0-\u00d6\u00d8-\u00de\u0391-\u03a9\u0410-\u042f]")


def _upper_bucket(text: str) -> str:
    head = text[:4000]
    n_letters = _LETTER.subn("", head)[1]
    if not n_letters:
        return "no letters"
    r = _UPPER.subn("", head)[1] / n_letters
    return "0%" if r == 0 else "<5%" if r < 0.05 else "<20%" if r < 0.2 else "<60%" if r < 0.6 else ">=60%"


class _SplitAttrs:
    def __init__(self) -> None:
        self.cat: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self.examples: dict[tuple[str, str, str], str] = {}
        self.overflow: set[str] = set()
        self.num: dict[str, list[tuple[float, str]]] = defaultdict(list)
        self.labeled = 0


class ShortcutDetector(Detector):
    group = "distribution"
    rules = ("SPURIOUS_SHORTCUT",)

    def __init__(self, *, purity: float, coverage: float, min_support: int, cramers_v_high: float,
                 min_samples: int) -> None:
        self.purity = purity
        self.coverage = coverage
        self.min_support = int(min_support)
        self.v_high = cramers_v_high
        self.min_samples = int(min_samples)
        self.splits: dict[str, _SplitAttrs] = {}
        self.saw_fraction = False

    # ---- collection --------------------------------------------------------------------------
    def _add(self, st: _SplitAttrs, attr: str, value: str, label: str, sid: str) -> None:
        values = st.cat[attr]
        if (value, label) not in values and len(values) >= MAX_VALUES:
            st.overflow.add(attr)
            return
        values[(value, label)] += 1
        st.examples.setdefault((attr, value, label), sid)

    def observe(self, chunk: SampleChunk) -> None:
        if chunk.labels is None:
            return
        infos: list[ImageInfo] | None = chunk.features.get("image")
        file_based = chunk.table is None or chunk.roles.label == "<folder>"
        if infos is None and not file_based and chunk.texts is None:
            return  # plain tabular: real features are not "shortcuts"
        st = self.splits.setdefault(chunk.split, _SplitAttrs())
        for i, raw in enumerate(chunk.labels):
            if raw is None or (isinstance(raw, float) and raw != raw):
                continue
            if isinstance(raw, float) and not raw.is_integer():
                self.saw_fraction = True
            label = str(raw)
            sid = chunk.sample_ids[i]
            st.labeled += 1
            if infos is not None:
                info = infos[i]
                if info.ok and info.width and info.height:
                    self._add(st, "resolution", f"{info.width}x{info.height}", label, sid)
                    self._add(st, "color_mode", info.mode or "?", label, sid)
                    self._add(st, "file_format", info.format or "?", label, sid)
                    st.num["file_size"].append((float(info.nbytes), label))
            if chunk.texts is not None:
                text = chunk.texts[i]
                if text:
                    st.num["text_length"].append((float(len(text)), label))
                    self._add(st, "uppercase_ratio", _upper_bucket(text), label, sid)
                    tok = _TOKEN.search(text)
                    self._add(st, "leading_token", tok.group(0).casefold() if tok else "<none>", label, sid)
            if file_based:
                path = sid.split("!")[-1]
                p = PurePosixPath(path)
                if p.suffix:
                    self._add(st, "extension", p.suffix.lower(), label, sid)
                lab = label.casefold()
                pattern = _DIGITS.sub("#", p.stem.casefold())
                if lab not in pattern and pattern != "#":
                    self._add(st, "filename_pattern", pattern, label, sid)
                dirs = [d for d in p.parts[:-1] if d.casefold() != lab and d.lower() not in SPLIT_TOKENS
                        and d.lower() not in GENERIC_DIRS]
                if dirs:
                    self._add(st, "subdirectory", "/".join(dirs[-2:]), label, sid)

    # ---- analysis ----------------------------------------------------------------------------
    def finalize(self, ctx: AuditContext) -> list[Finding]:
        if not self.splits:
            return []
        ref = order_splits(list(self.splits))[0]
        st = self.splits[ref]
        if st.labeled < self.min_samples:
            return []
        out: list[Finding] = []
        for attr, table in sorted(st.cat.items()):
            if attr in st.overflow:
                continue
            f = self._categorical(ref, st, attr, table)
            if f is not None:
                out.append(f)
        for attr, pairs in sorted(st.num.items()):
            f = self._numeric(ref, attr, pairs)
            if f is not None:
                out.append(f)
        return out

    def _evaluate(self, table: Counter[tuple[str, str]]) -> tuple[float, list[tuple[str, str, int, float, float, float]]]:
        values = Counter[str]()
        classes = Counter[str]()
        for (v, c), n in table.items():
            values[v] += n
            classes[c] += n
        n = sum(values.values())
        if len(values) < 2 or len(classes) < 2 or not looks_categorical(classes, n, self.saw_fraction):
            return 0.0, []
        chi2 = 0.0
        for v, nv in values.items():
            for c, nc in classes.items():
                exp = nv * nc / n
                chi2 += (table.get((v, c), 0) - exp) ** 2 / exp
        v_stat = math.sqrt(chi2 / (n * (min(len(values), len(classes)) - 1)))
        hits = []
        for (v, c), k in table.items():
            nv, nc = values[v], classes[c]
            if nv < self.min_support:
                continue
            purity, coverage = k / nv, k / nc
            if purity >= self.purity and coverage >= self.coverage:
                lift = purity / (nc / n)
                hits.append((v, c, k, purity, coverage, lift))
        hits.sort(key=lambda h: (-h[5], -h[2], h[0], h[1]))
        return v_stat, hits

    def _severity(self, v_stat: float, hits: list[tuple[str, str, int, float, float, float]]) -> Severity | None:
        if not hits:
            return None
        best_lift = max(h[5] for h in hits)
        if v_stat >= self.v_high and best_lift >= 1.5:
            return Severity.HIGH
        if best_lift >= 3:
            return Severity.WARN
        return None

    def _categorical(self, ref: str, st: _SplitAttrs, attr: str, table: Counter[tuple[str, str]]) -> Finding | None:
        n_values = len({v for v, _ in table})
        if n_values > MAX_REPORTED_VALUES and attr != "leading_token":
            return None
        v_stat, hits = self._evaluate(table)
        sev = self._severity(v_stat, hits)
        if sev is None:
            return None
        title = CATEGORICAL.get(attr, attr)
        desc = "; ".join(f"{title} {v!r} -> label {c!r} ({p:.0%} pure, covers {cov:.0%} of the class)"
                         for v, c, _k, p, cov, _l in hits[:3])
        ev = [Evidence(sample_id=st.examples[(attr, v, c)], split=ref, detail=f"{attr}={v} label={c}")
              for v, c, *_ in hits]
        return make_finding(
            "SPURIOUS_SHORTCUT",
            f"{title} predicts the label in {ref}: {desc}",
            affected_count=sum(h[2] for h in hits), total=st.labeled, severity=sev, evidence=ev,
            scope=Scope(splits=(ref,), column=attr),
            details={"attribute": attr, "cramers_v": round(v_stat, 3), "distinct_values": n_values,
                     "associations": [{"value": v, "label": c, "count": k, "purity": round(p, 4),
                                       "coverage": round(cov, 4), "lift": round(lift, 2)}
                                      for v, c, k, p, cov, lift in hits[:20]]},
        )

    def _numeric(self, ref: str, attr: str, pairs: list[tuple[float, str]]) -> Finding | None:
        if len(pairs) < self.min_samples:
            return None
        x = np.array([p[0] for p in pairs])
        labels = np.array([p[1] for p in pairs])
        classes = Counter(labels.tolist())
        if len(classes) < 2 or not looks_categorical(classes, len(x), self.saw_fraction):
            return None
        cuts = np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9)))
        if len(cuts) == 0:
            return None
        # Cramér's V over decile bins
        bins = np.searchsorted(cuts, x, side="right")
        binned = Counter[tuple[str, str]]()
        for b, c in zip(bins.tolist(), labels.tolist(), strict=True):
            binned[(str(b), c)] += 1
        v_stat, _ = self._evaluate(binned)
        n = len(x)
        best: tuple[float, str, str, int, float, float] | None = None
        for t in cuts.tolist():
            for side, mask in (("<=", x <= t), (">", x > t)):
                nv = int(mask.sum())
                if nv < self.min_support or nv == n:
                    continue
                sub = Counter(labels[mask].tolist())
                c, k = sub.most_common(1)[0]
                purity, coverage = k / nv, k / classes[c]
                if purity >= self.purity and coverage >= self.coverage:
                    lift = purity / (classes[c] / n)
                    if best is None or lift > best[0]:
                        best = (lift, f"{side} {t:g}", c, k, purity, coverage)
        if best is None:
            return None
        lift, cond, c, k, purity, coverage = best
        sev = self._severity(v_stat, [(cond, c, k, purity, coverage, lift)])
        if sev is None:
            return None
        title, unit = NUMERIC[attr]
        return make_finding(
            "SPURIOUS_SHORTCUT",
            f"{title} predicts the label in {ref}: {title} {cond} {unit} -> label {c!r} "
            f"({purity:.0%} pure, covers {coverage:.0%} of the class)",
            affected_count=k, total=n, severity=sev, scope=Scope(splits=(ref,), column=attr),
            details={"attribute": attr, "cramers_v": round(v_stat, 3), "condition": f"{cond} {unit}",
                     "label": c, "purity": round(purity, 4), "coverage": round(coverage, 4), "lift": round(lift, 2)},
        )
