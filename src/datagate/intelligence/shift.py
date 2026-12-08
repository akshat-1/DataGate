"""Distribution shift between splits: embedding clusters and an out-of-fold domain classifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClusterShift:
    cluster: int
    train_count: int
    eval_count: int
    train_share: float
    eval_share: float
    ratio: float  # inf when the cluster has no training members
    eval_members: np.ndarray  # indices into the eval matrix


def n_clusters(n: int) -> int:
    return int(min(64, max(8, n // 200), max(2, n // 10)))


def cluster_shift(train: np.ndarray, evals: list[np.ndarray], seed: int, *, ratio: float,
                  min_support: int) -> list[list[ClusterShift]]:
    from sklearn.cluster import MiniBatchKMeans

    X = np.vstack([train, *evals]).astype(np.float32)
    k = n_clusters(len(X))
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(X)
    labels = km.labels_
    tr = labels[: len(train)]
    tr_counts = np.bincount(tr, minlength=k)
    out: list[list[ClusterShift]] = []
    off = len(train)
    for ev in evals:
        el = labels[off: off + len(ev)]
        off += len(ev)
        ev_counts = np.bincount(el, minlength=k)
        found: list[ClusterShift] = []
        for c in range(k):
            if ev_counts[c] < min_support:
                continue
            ts, es = tr_counts[c] / max(len(train), 1), ev_counts[c] / max(len(ev), 1)
            r = float("inf") if tr_counts[c] == 0 else es / ts
            if r >= ratio:
                found.append(ClusterShift(c, int(tr_counts[c]), int(ev_counts[c]), float(ts), float(es), r,
                                          np.flatnonzero(el == c)))
        found.sort(key=lambda s: (-s.ratio, -s.eval_count))
        out.append(found)
    return out


def domain_auc(train: np.ndarray, ev: np.ndarray, seed: int, max_per_side: int = 5000) -> float:
    """Out-of-fold ROC AUC of a logistic train-vs-eval classifier on balanced subsamples (0.5 = no shift)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    n = min(len(train), len(ev), max_per_side)
    a = train[rng.choice(len(train), n, replace=False)]
    b = ev[rng.choice(len(ev), n, replace=False)]
    X = np.vstack([a, b]).astype(np.float64)
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=folds, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def project(mats: dict[str, np.ndarray], seed: int, k: int = 64, fit_max: int = 5_000) -> dict[str, np.ndarray]:
    """Randomized-PCA projection to `k` dims for clustering and linear probes (kNN keeps full embeddings)."""
    dim = next(iter(mats.values())).shape[1] if mats else 0
    if dim <= k:
        return mats
    from sklearn.decomposition import PCA

    X = np.vstack(list(mats.values()))
    rng = np.random.default_rng(seed)
    fit = X if len(X) <= fit_max else X[rng.choice(len(X), fit_max, replace=False)]
    pca = PCA(n_components=min(k, len(fit)), svd_solver="randomized", iterated_power=2,
              random_state=seed).fit(fit)
    return {s: pca.transform(m).astype(np.float32) for s, m in mats.items()}
