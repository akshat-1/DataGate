"""Label-error candidates via confident learning on out-of-fold kNN + linear-probe probabilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from datagate.intelligence.encoders import l2_normalize
from datagate.intelligence.knn import topk_cosine


@dataclass
class Suspect:
    index: int  # row in the analysed matrix
    given: int
    suggested: int
    p_given: float
    p_suggested: float
    margin: float  # p(given) - max p(other); most negative = most suspicious


def oof_probabilities(X: np.ndarray, y: np.ndarray, n_classes: int, seed: int, k: int = 10,
                      X_linear: np.ndarray | None = None) -> np.ndarray:
    """Average of out-of-fold kNN (cosine on X) and logistic-regression (on X_linear, default X) probabilities."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    counts = np.bincount(y, minlength=n_classes)
    folds = StratifiedKFold(n_splits=int(min(5, int(np.min(counts[counts > 0])))), shuffle=True, random_state=seed)
    Xn = l2_normalize(X)
    XL = X if X_linear is None else X_linear
    p_knn = np.zeros((len(y), n_classes))
    p_lr = np.zeros((len(y), n_classes))
    for tr, te in folds.split(X, y):
        sims, idx = topk_cosine(Xn[te], Xn[tr], k)
        w = np.maximum(sims, 0.0) + 1e-3
        votes = np.zeros((len(te), n_classes))
        np.add.at(votes, (np.repeat(np.arange(len(te)), idx.shape[1]), y[tr][idx].ravel()), w.ravel())
        p_knn[te] = (votes + 0.1 / n_classes) / (votes.sum(axis=1, keepdims=True) + 0.1)
        present = np.unique(y[tr])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        clf.fit(XL[tr], y[tr])
        p_lr[np.ix_(te, present)] = clf.predict_proba(XL[te])
    return 0.5 * (p_knn + p_lr)


def balanced_accuracy(P: np.ndarray, y: np.ndarray) -> float:
    pred = P.argmax(axis=1)
    recalls = [float((pred[y == c] == c).mean()) for c in np.unique(y)]
    return float(np.mean(recalls))


def min_useful_accuracy(n_classes: int) -> float:
    """Confident learning is only meaningful when the probe beats chance clearly: halfway to perfect."""
    chance = 1.0 / n_classes
    return chance + 0.5 * (1.0 - chance)


def find_suspects(P: np.ndarray, y: np.ndarray) -> list[Suspect]:
    n_classes = P.shape[1]
    thresholds = np.array([P[y == c, c].mean() if np.any(y == c) else 1.0 for c in range(n_classes)])
    p_given = P[np.arange(len(y)), y]
    other = P.copy()
    other[np.arange(len(y)), y] = -1.0
    best_other = other.argmax(axis=1)
    p_best = other[np.arange(len(y)), best_other]
    suspect = (best_other != y) & (p_best > p_given) & (p_given < thresholds[y])
    out = [Suspect(int(i), int(y[i]), int(best_other[i]), float(p_given[i]), float(p_best[i]),
                   float(p_given[i] - p_best[i])) for i in np.flatnonzero(suspect)]
    out.sort(key=lambda s: (s.margin, s.index))
    return out
