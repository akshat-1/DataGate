"""SemanticDetector: bounded embedding sample per split during the scan, then semantic analyses at finalize."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from datagate.checks.base import AuditContext, Detector
from datagate.checks.leakage.common import pair_evidence
from datagate.checks.leakage.store import FingerprintStore
from datagate.config.loader import ResolvedConfig
from datagate.connectors.layout import order_splits
from datagate.core.determinism import h64
from datagate.core.findings import make_finding
from datagate.core.hashing import popcount64
from datagate.core.models import ConfidenceBasis, Evidence, Finding, Scope, Severity
from datagate.core.records import Modality, SampleChunk
from datagate.intelligence.encoders import Encoder, PrecomputedEncoder, l2_normalize, make_encoder, require
from datagate.intelligence.knn import topk_cosine
from datagate.intelligence.sampler import BottomK, Item

log = logging.getLogger("datagate.semantic")
SNIPPET = 160
ENCODE_BATCH = 256


class SemanticDetector(Detector):
    group = "semantic"
    rules = ("SEMANTIC_DUP_CROSS_SPLIT", "EMBEDDING_OUTLIER", "CLUSTER_SHIFT", "COVARIATE_SHIFT",
             "SUSPECTED_LABEL_ERROR", "SEMANTIC_SKIPPED")

    def __init__(self, cfg: ResolvedConfig, store: FingerprintStore | None = None, thumbnails: bool = True) -> None:
        require("sklearn", "semantic analysis")
        self.cfg = cfg
        self.sem = cfg.raw.semantic
        self.seed = cfg.raw.seed
        self.store = store
        self.thumbnails = thumbnails
        self.label_noise = self.sem.label_noise
        self._encoder: Encoder | PrecomputedEncoder | None = None
        if self.sem.embeddings:  # validate the file before the scan starts
            self._encoder = make_encoder(self.sem, self.seed)
        self.samplers: dict[str, BottomK] = {}
        self.kind: str | None = None  # text | image | tabular | timeseries
        self.gidx = 0
        self.missing_precomputed = 0
        self.encode_seconds = 0.0
        self._train_name: str | None = None
        self._eval_knn: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # eval split -> top-k train neighbours

    # ---- sampling ----------------------------------------------------------------------------
    def _cap(self, split: str) -> int:
        return self.sem.max_train if _is_train(split) else self.sem.max_eval

    def _sampler(self, split: str) -> BottomK:
        if split not in self.samplers:
            self.samplers[split] = BottomK(self._cap(split))
        return self.samplers[split]

    def _priority(self, sample_id: str) -> int:
        return h64(sample_id, seed=self.seed)

    def wants(self, split: str, sample_id: str) -> bool:
        """Predicate for the feature extractor: keep decoded pixels only for samples that may be encoded."""
        if isinstance(self._encoder, PrecomputedEncoder):
            return False
        return self._sampler(split).wants(self._priority(sample_id))

    def encoder(self) -> Encoder | PrecomputedEncoder:
        if self._encoder is None:
            self._encoder = make_encoder(self.sem, self.seed, self.cfg.raw.workers)
        return self._encoder

    def observe(self, chunk: SampleChunk) -> None:
        n = len(chunk)
        base = self.gidx
        self.gidx += n
        if n == 0:
            return
        if self.kind is None:
            self.kind = ("text" if chunk.texts is not None else "image" if chunk.images is not None
                         else "timeseries" if chunk.modality == Modality.TIMESERIES else "tabular")
        sampler = self._sampler(chunk.split)
        sampler.seen += n
        labels = chunk.labels or [None] * n
        pre = self._encoder if isinstance(self._encoder, PrecomputedEncoder) else None
        picked: list[tuple[int, int]] = []  # (row in chunk, priority)
        for i, sid in enumerate(chunk.sample_ids):
            pr = self._priority(sid)
            if sampler.wants(pr):
                picked.append((i, pr))
        if not picked:
            return
        rows = chunk.table.to_pylist() if self.kind in ("tabular", "timeseries") and chunk.table is not None \
            and pre is None else None
        feature_cols = None
        if rows is not None:
            skip = chunk.roles.non_feature()
            feature_cols = [c for c in (chunk.table.column_names if chunk.table is not None else []) if c not in skip]
        pending: list[tuple[int, Item, Any]] = []
        for i, pr in picked:
            sid = chunk.sample_ids[i]
            label = labels[i]
            item = Item(gidx=base + i, sample_id=sid, label=None if label is None else str(label), snippet=None)
            if pre is not None:
                vec = pre.lookup(sid)
                if vec is None:
                    self.missing_precomputed += 1
                    continue
                item.vec = vec.astype(np.float16)
                if chunk.texts is not None:
                    raw = chunk.texts[i] or ""
                    item.snippet, item.tokens = raw[:SNIPPET], len(raw.split())
                sampler.add(pr, item)
            elif self.kind == "text":
                text = (chunk.texts or [None] * n)[i]
                if not text or not text.strip():
                    continue
                item.snippet = text[:SNIPPET]
                item.tokens = len(text.split())
                pending.append((pr, item, text))
            elif self.kind == "image":
                info = chunk.features.get("image", [None] * n)[i]
                pixels = getattr(info, "pixels", None)
                if pixels is None:
                    continue
                pending.append((pr, item, pixels))
            elif rows is not None and feature_cols is not None:
                item.row = {c: rows[i].get(c) for c in feature_cols}
                sampler.add(pr, item)
        for s in range(0, len(pending), ENCODE_BATCH):
            batch = pending[s:s + ENCODE_BATCH]
            t0 = time.perf_counter()
            enc = self.encoder()
            payloads = [p for _, _, p in batch]
            vecs = enc.encode_texts(payloads) if self.kind == "text" else enc.encode_images(payloads)
            self.encode_seconds += time.perf_counter() - t0
            for (pr, item, _), v in zip(batch, vecs, strict=True):
                item.vec = np.asarray(v, dtype=np.float16)
                sampler.add(pr, item)

    # ---- finalize ----------------------------------------------------------------------------
    def finalize(self, ctx: AuditContext) -> list[Finding]:
        t0 = time.perf_counter()
        if not self.samplers:
            return []
        splits = order_splits(list(self.samplers))
        train_name = next((s for s in splits if _is_train(s)), splits[0])
        self._train_name = train_name
        data: dict[str, tuple[list[Item], np.ndarray]] = {}
        tab_rows: dict[str, list[Item]] = {}
        for s in splits:
            items = self.samplers[s].items()
            if self.kind in ("tabular", "timeseries") and items and items[0].vec is None:
                tab_rows[s] = items
            else:
                vec_items = [it for it in items if it.vec is not None]
                if vec_items:
                    data[s] = (vec_items, l2_normalize(np.stack([it.vec for it in vec_items if it.vec is not None])
                                                       .astype(np.float32)))
        if tab_rows:
            data = self._tabular_matrices(tab_rows)
        out: list[Finding] = []
        if self.missing_precomputed:
            covered = sum(len(v[0]) for v in data.values())
            if covered < self.missing_precomputed:
                out.append(self._skip(f"embeddings were missing for {self.missing_precomputed} sampled samples "
                                      f"(only {covered} matched the report's sample ids)",
                                      {"missing": self.missing_precomputed, "matched": covered}))
        sampled = any(not self.samplers[s].complete for s in splits)
        basis = ConfidenceBasis.BOUNDED_ESTIMATE if sampled or ctx.bounded else ConfidenceBasis.EXACT_OBSERVED
        details_base = {"encoder": self._encoder.name if self._encoder is not None else
                        ("tabular-features" if tab_rows else None),
                        "sampled": {s: len(data[s][0]) for s in data},
                        "seen": {s: self.samplers[s].seen for s in splits}}
        train = data.get(train_name)
        evals = [s for s in splits if s != train_name and s in data]
        if train is None or len(train[0]) < 2:
            out.append(self._skip(f"no usable embeddings for the training split '{train_name}'", details_base))
        elif not evals:
            if not self.label_noise:
                out.append(self._skip("only one split: cross-split semantic checks need an evaluation split",
                                      details_base))
        else:
            k = int(self.cfg.threshold("outlier_k"))
            self._eval_knn = {s: topk_cosine(data[s][1], train[1], k) for s in evals}
            if self.kind in ("text", "image") or (self.kind not in ("tabular", "timeseries") and self._encoder):
                out += self._semantic_dups(train, {s: data[s] for s in evals}, basis, details_base)
            if self.kind != "timeseries":
                out += self._outliers(train, {s: data[s] for s in evals}, basis)
                out += self._shift(train, {s: data[s] for s in evals}, basis, details_base)
        if self.label_noise:
            out += self._label_noise(data, splits, basis)
        log.debug("semantic finalize %.2fs (encode %.2fs)", time.perf_counter() - t0, self.encode_seconds)
        return out

    def _tabular_matrices(self, rows: dict[str, list[Item]]) -> dict[str, tuple[list[Item], np.ndarray]]:
        from datagate.intelligence.tabular import feature_matrix

        order = list(rows)
        all_items = [it for s in order for it in rows[s]]
        X, _ = feature_matrix([it.row or {} for it in all_items])
        out: dict[str, tuple[list[Item], np.ndarray]] = {}
        if X.shape[1] == 0:
            return out
        off = 0
        for s in order:
            n = len(rows[s])
            out[s] = (rows[s], X[off:off + n])
            off += n
        return out

    def _skip(self, why: str, details: dict[str, Any]) -> Finding:
        return make_finding("SEMANTIC_SKIPPED", f"semantic analysis: {why}", affected_count=0, details=details,
                            scope=Scope(column=why[:40]))

    # ---- semantic duplicates -------------------------------------------------------------------
    def _threshold(self) -> float:
        key = "semantic_text_cosine" if self.kind == "text" else "semantic_image_cosine"
        if key in self.cfg.raw.thresholds:
            return float(self.cfg.raw.thresholds[key])
        enc = self._encoder
        default = None
        if enc is not None:
            default = enc.text_threshold if self.kind == "text" else enc.image_threshold
        return float(default) if default is not None else float(self.cfg.threshold(key))

    def _hash_matched(self) -> Callable[[int, int], bool]:
        st = self.store
        if st is None or not st.sample_ids:
            return lambda a, b: False
        content, valid = st.content.view(), st.valid.view()
        ph, dh, has_ph = st.phash.view(), st.dhash.view(), st.has_phash.view()
        mh, has_mh = st.minhash.view(), st.has_minhash.view()
        ham = int(self.cfg.threshold("near_dup_image_hamming"))
        jac = float(self.cfg.threshold("near_dup_text_jaccard"))
        n = len(content)

        def matched(a: int, b: int) -> bool:
            if a >= n or b >= n:
                return False
            if valid[a] and valid[b] and content[a] == content[b]:
                return True
            if has_ph[a] and has_ph[b]:
                dp = int(popcount64(np.array([ph[a] ^ ph[b]], dtype=np.uint64))[0])
                dd = int(popcount64(np.array([dh[a] ^ dh[b]], dtype=np.uint64))[0])
                if dp <= ham and dd <= 2 * ham + 2:
                    return True
            return bool(has_mh[a] and has_mh[b] and float((mh[a] == mh[b]).mean()) >= jac)

        return matched

    def _evidence(self, a: Item, b: Item, split_a: str, split_b: str, detail: str) -> Evidence:
        st = self.store
        if st is not None and b.gidx < len(st.sample_ids) and st.sample_ids[b.gidx] == b.sample_id \
                and st.sample_ids[a.gidx] == a.sample_id:
            ev = pair_evidence(st, a.gidx, b.gidx, detail, self.thumbnails)
            if b.snippet and st.snippet(b.gidx) is None:  # store keeps only the first 20k snippets
                ev = ev.model_copy(update={"detail": f"{detail} | {b.snippet!r} ~ {a.snippet!r}"})
            return ev
        if b.snippet:
            detail = f"{detail} | {b.snippet!r} ~ {a.snippet!r}"
        return Evidence(sample_id=b.sample_id, split=split_b, detail=detail, related_sample_id=a.sample_id,
                        related_split=split_a)

    def _semantic_dups(self, train: tuple[list[Item], np.ndarray], evals: dict[str, tuple[list[Item], np.ndarray]],
                       basis: ConfidenceBasis, details_base: dict[str, Any]) -> list[Finding]:
        thr = self._threshold()
        min_tokens = int(self.cfg.threshold("semantic_min_tokens"))
        matched = self._hash_matched()
        titems, tmat = train
        hits: list[tuple[float, str, Item, Item]] = []
        by_split: dict[str, int] = {}
        skipped_hash = 0
        eval_total = 0
        for s, (items, mat) in evals.items():
            eval_total += len(items)
            sims, idx = self._eval_knn[s] if s in self._eval_knn else topk_cosine(mat, tmat, 1)
            for i in np.flatnonzero(sims[:, 0] >= thr):
                a, b = titems[int(idx[i, 0])], items[int(i)]
                if self.kind == "text" and (b.tokens < min_tokens or a.tokens < min_tokens):
                    continue
                if matched(a.gidx, b.gidx):
                    skipped_hash += 1
                    continue
                hits.append((float(sims[i, 0]), s, a, b))
                by_split[s] = by_split.get(s, 0) + 1
        if not hits:
            return []
        hits.sort(key=lambda h: (-h[0], h[3].sample_id))
        cap = self.cfg.raw.report.max_evidence
        ev: list[Evidence] = []
        conflicting = 0
        for sim, s, a, b in hits:
            differ = a.label is not None and b.label is not None and a.label != b.label
            conflicting += differ
            if len(ev) < cap:
                detail = f"cosine {sim:.3f}" + (f"; labels differ ({b.label!r} vs {a.label!r})" if differ else "")
                ev.append(self._evidence(a, b, self._train_name or "train", s, detail))
        return [make_finding(
            "SEMANTIC_DUP_CROSS_SPLIT",
            f"{len(hits)} sampled evaluation {self.kind} samples are semantic near-copies of training samples "
            f"(cosine ≥ {thr:.2f}; {', '.join(f'{k}: {v}' for k, v in sorted(by_split.items()))})"
            + (f"; {conflicting} with a different label" if conflicting else ""),
            affected_count=len(hits), total=eval_total, evidence=ev, max_evidence=cap, confidence=basis,
            scope=Scope(splits=tuple(sorted(by_split)), column="semantic"),
            details={**details_base, "cosine_min": thr, "by_split": by_split, "conflicting_labels": conflicting,
                     "already_reported_by_hash_rules": skipped_hash},
        )]

    # ---- outliers ----------------------------------------------------------------------------
    def _outliers(self, train: tuple[list[Item], np.ndarray], evals: dict[str, tuple[list[Item], np.ndarray]],
                  basis: ConfidenceBasis) -> list[Finding]:
        k = int(self.cfg.threshold("outlier_k"))
        titems, tmat = train
        if len(titems) < 3 * k:
            return []
        rng = np.random.default_rng(self.seed)
        ref_q = rng.choice(len(titems), min(len(titems), 2000), replace=False)
        sims, _ = topk_cosine(tmat[ref_q], tmat, k, self_idx=ref_q)
        ref_scores = 1.0 - sims.mean(axis=1)
        q1, q3 = np.quantile(ref_scores, [0.25, 0.75])
        cut = float(q3 + self.cfg.threshold("outlier_iqr_k") * (q3 - q1))
        warn_ratio = self.cfg.threshold("outlier_warn_ratio")
        out: list[Finding] = []
        cap = self.cfg.raw.report.max_evidence
        for s, (items, mat) in evals.items():
            sims, _ = self._eval_knn[s] if s in self._eval_knn else topk_cosine(mat, tmat, k)
            scores = 1.0 - sims.mean(axis=1)
            flagged = np.flatnonzero(scores > cut)
            if not len(flagged):
                continue
            flagged = flagged[np.argsort(-scores[flagged], kind="stable")]
            ratio = len(flagged) / len(items)
            sev = Severity.WARN if ratio > warn_ratio else None
            ev = [Evidence(sample_id=items[i].sample_id, split=s,
                           detail=f"distance {scores[i]:.3f} > {cut:.3f}"
                           + (f" | {items[i].snippet!r}" if items[i].snippet else ""),
                           thumbnail=self._thumb(items[i])) for i in flagged[:cap]]
            out.append(make_finding(
                "EMBEDDING_OUTLIER",
                f"{len(flagged)} of {len(items)} sampled '{s}' samples are far from all training samples "
                f"(mean distance to {k} nearest > {cut:.3f}, Q3 + {self.cfg.threshold('outlier_iqr_k'):g}·IQR)",
                affected_count=len(flagged), total=len(items), evidence=ev, max_evidence=cap, severity=sev,
                confidence=basis, scope=Scope(splits=(s,), column="semantic"),
                details={"cutoff": cut, "k": k, "top": [{"sample_id": items[i].sample_id, "score": float(scores[i])}
                                                       for i in flagged[:50]]}))
        return out

    def _thumb(self, item: Item) -> str | None:
        st = self.store
        if not self.thumbnails or st is None or item.gidx >= len(st.sample_ids):
            return None
        if st.sample_ids[item.gidx] != item.sample_id:
            return None
        return st.thumbnail(item.gidx)

    # ---- shift -------------------------------------------------------------------------------
    def _shift(self, train: tuple[list[Item], np.ndarray], evals: dict[str, tuple[list[Item], np.ndarray]],
               basis: ConfidenceBasis, details_base: dict[str, Any]) -> list[Finding]:
        from datagate.intelligence.shift import cluster_shift, domain_auc, project

        min_n = int(self.cfg.threshold("shift_min_samples"))
        titems, tmat = train
        usable = {s: v for s, v in evals.items() if len(v[0]) >= min_n}
        if len(titems) < min_n or not usable:
            return [self._skip(f"distribution-shift checks need ≥ {min_n} sampled samples per split",
                               details_base)]
        out: list[Finding] = []
        names = list(usable)
        low = project({"<train>": tmat, **{s: usable[s][1] for s in names}}, self.seed)
        tmat = low["<train>"]
        shifts = cluster_shift(tmat, [low[s] for s in names], self.seed,
                               ratio=self.cfg.threshold("cluster_shift_ratio"),
                               min_support=int(self.cfg.threshold("cluster_min_support")))
        cap = self.cfg.raw.report.max_evidence
        for s, found in zip(names, shifts, strict=True):
            if not found:
                continue
            items = usable[s][0]
            members = sum(f.eval_count for f in found)
            ev: list[Evidence] = []
            for f in found:
                for i in f.eval_members[: max(1, cap // len(found))]:
                    it = items[int(i)]
                    ev.append(Evidence(sample_id=it.sample_id, split=s,
                                       detail=f"cluster {f.cluster}: {f.eval_share:.1%} of {s} vs "
                                              f"{f.train_share:.1%} of train"
                                              + (f" | {it.snippet!r}" if it.snippet else ""),
                                       thumbnail=self._thumb(it)))
            worst = found[0]
            ratio_txt = "absent from train" if worst.ratio == float("inf") else f"{worst.ratio:.1f}× over-represented"
            out.append(make_finding(
                "CLUSTER_SHIFT",
                f"{len(found)} embedding cluster(s) hold {members} of {len(items)} sampled '{s}' samples but are "
                f"rare in train (worst: cluster {worst.cluster}, {ratio_txt})",
                affected_count=members, total=len(items), evidence=ev, max_evidence=cap, confidence=basis,
                scope=Scope(splits=(s,), column="semantic"),
                details={"clusters": [{"cluster": f.cluster, "train": f.train_count, "eval": f.eval_count,
                                       "ratio": None if f.ratio == float("inf") else round(f.ratio, 2)}
                                      for f in found]}))
        warn, high = self.cfg.threshold("covariate_auc_warn"), self.cfg.threshold("covariate_auc_high")
        for s in names:
            auc = domain_auc(tmat, low[s], self.seed)
            if auc < warn:
                continue
            out.append(make_finding(
                "COVARIATE_SHIFT",
                f"a classifier tells '{s}' from train with out-of-fold ROC AUC {auc:.2f} (0.5 = same distribution)",
                affected_count=len(usable[s][0]), total=len(usable[s][0]),
                severity=Severity.HIGH if auc >= high else None, confidence=basis,
                scope=Scope(splits=(self._train_name or "train", s), column="semantic"),
                details={"auc": round(auc, 4), "auc_warn": warn, "auc_high": high,
                         "encoder": details_base.get("encoder")}))
        return out

    # ---- label noise ---------------------------------------------------------------------------
    def _label_noise(self, data: dict[str, tuple[list[Item], np.ndarray]], splits: list[str],
                     basis: ConfidenceBasis) -> list[Finding]:
        from datagate.checks.distribution.labels import looks_categorical
        from datagate.intelligence.label_noise import (
            balanced_accuracy,
            find_suspects,
            min_useful_accuracy,
            oof_probabilities,
        )

        items: list[Item] = []
        mats: list[np.ndarray] = []
        split_of: list[str] = []
        for s in splits:
            if s not in data:
                continue
            its, mat = data[s]
            keep = [i for i, it in enumerate(its) if it.label is not None]
            items += [its[i] for i in keep]
            mats.append(mat[keep])
            split_of += [s] * len(keep)
        max_n = int(self.cfg.threshold("label_noise_max_samples"))
        if len(items) > max_n:
            sel = np.sort(np.random.default_rng(self.seed).choice(len(items), max_n, replace=False))
            items = [items[i] for i in sel]
            split_of = [split_of[i] for i in sel]
            X = np.vstack(mats)[sel]
            basis = ConfidenceBasis.BOUNDED_ESTIMATE
        else:
            X = np.vstack(mats) if mats else np.zeros((0, 0), dtype=np.float32)
        labels = [str(it.label) for it in items]
        counts_all = Counter(labels)
        if len(items) < 50 or not looks_categorical(counts_all, len(labels), any(_fraction(v) for v in counts_all)):
            return [self._skip("label-noise analysis needs ≥ 50 labelled samples of a categorical label",
                               {"labelled": len(items)})]
        names = sorted(counts_all)
        min_class = int(self.cfg.threshold("label_noise_min_class"))
        counts = dict(counts_all)
        names = [c for c in names if counts[c] >= min_class]
        if len(names) < 2:
            return [self._skip("label-noise analysis needs ≥ 2 classes with enough samples", {"classes": counts})]
        code = {c: i for i, c in enumerate(names)}
        keep = [i for i, lab in enumerate(labels) if lab in code]
        y = np.array([code[labels[i]] for i in keep], dtype=np.int64)
        from datagate.intelligence.shift import project

        Xk = X[keep]
        P = oof_probabilities(Xk, y, len(names), self.seed, X_linear=project({"x": Xk}, self.seed)["x"])
        bal, need = balanced_accuracy(P, y), min_useful_accuracy(len(names))
        if bal < need:
            return [self._skip(f"labels are not predictable enough from the {self.kind} features for label-error "
                               f"detection (out-of-fold balanced accuracy {bal:.2f} < {need:.2f})",
                               {"balanced_accuracy": round(bal, 4), "required": round(need, 4)})]
        suspects = find_suspects(P, y)
        if not suspects:
            return []
        ratio = len(suspects) / len(keep)
        sev = Severity.WARN if ratio >= self.cfg.threshold("label_noise_warn_ratio") else Severity.INFO
        rows: list[dict[str, Any]] = []
        for sp in suspects[: int(self.cfg.threshold("label_noise_max_suspects"))]:
            it = items[keep[sp.index]]
            rows.append({"sample_id": it.sample_id, "split": split_of[keep[sp.index]], "given": names[sp.given],
                         "suggested": names[sp.suggested], "p_given": round(sp.p_given, 4),
                         "p_suggested": round(sp.p_suggested, 4), "margin": round(sp.margin, 4)})
        cap = self.cfg.raw.report.max_evidence
        ev = [Evidence(sample_id=r["sample_id"], split=r["split"],
                       detail=f"labelled {r['given']!r}, looks like {r['suggested']!r} "
                              f"(p={r['p_given']:.2f} vs {r['p_suggested']:.2f})"
                              + (f" | {items[keep[sp.index]].snippet!r}" if items[keep[sp.index]].snippet else ""),
                       thumbnail=self._thumb(items[keep[sp.index]]))
              for r, sp in zip(rows[:cap], suspects[:cap], strict=False)]
        return [make_finding(
            "SUSPECTED_LABEL_ERROR",
            f"{len(suspects)} of {len(keep)} sampled labelled samples ({ratio:.1%}) look mislabeled "
            "(out-of-fold kNN + linear probe disagree confidently)",
            affected_count=len(suspects), total=len(keep), evidence=ev, max_evidence=cap, severity=sev,
            confidence=basis, scope=Scope(column="semantic"),
            details={"suspects": rows, "classes": names, "balanced_accuracy": round(bal, 4), "method": "confident learning, 5-fold OOF kNN(k=10) + "
                     "logistic regression"})]


def _fraction(v: str) -> bool:
    try:
        x = float(v)
    except ValueError:
        return False
    return x == x and not x.is_integer()


def _is_train(split: str) -> bool:
    return split.lower() in ("train", "training", "trn")
