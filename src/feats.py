"""Shared helpers for the A / B / D real-data experiments (frozen features + linear heads)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
P = 0.95
QS = (0.95, 0.8, 0.5, 0.3, 0.1)
ALPHAS = tuple(np.round(np.arange(0.0, 2.1001, 0.1), 2))
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
# E8 protocol: class-balanced training set with agreement p = 0.95 (per class: agreeing, disagreeing)
PROTOCOL_SIZES = {"waterbirds": (1057, 56), "celeba": (4000, 211)}


def load(dataset, backbone="resnet50"):
    """X (standardized on the official train split), y, place, agree, group, split."""
    z = np.load(ROOT / "data" / f"{dataset}_{backbone}.npz")
    X = z["X"].astype(np.float64)
    y, place, split = z["y"].astype(int), z["place"].astype(int), z["split"].astype(int)
    X = StandardScaler().fit(X[split == 0]).transform(X)
    agree = (y == place).astype(int)
    g = 2 * y + agree       # 0: y=0 disagree, 1: y=0 agree, 2: y=1 disagree, 3: y=1 agree
    return X, y, place, agree, g, split


def protocol_train(dataset, y, agree, split, rng, frac=1.0):
    """E8-style training set: per class n_agree agreeing + n_dis disagreeing examples (p = 0.95)."""
    n_agr, n_dis = PROTOCOL_SIZES[dataset]
    n_agr, n_dis = max(1, int(round(frac * n_agr))), max(1, int(round(frac * n_dis)))
    tr = np.where(split == 0)[0]
    out = []
    for c in (0, 1):
        for ag, k in ((1, n_agr), (0, n_dis)):
            pool = tr[(y[tr] == c) & (agree[tr] == ag)]
            out.append(rng.choice(pool, k, replace=False))
    return np.concatenate(out)


def alpha_weights(g, alpha):
    cnt = np.bincount(g, minlength=4).astype(float)
    return (1 - alpha) + alpha * len(g) / (4 * cnt[g])


def world_weights(g, r):
    """Weights that make a set class-balanced with agreement rate r."""
    cnt = np.bincount(g, minlength=4).astype(float)
    target = np.array([(1 - r) / 2, r / 2, (1 - r) / 2, r / 2])
    return target[g] / np.maximum(cnt[g], 1) * len(g)


def logreg(X, y, w=None, C=1.0, max_iter=2000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(C=C, max_iter=max_iter).fit(X, y, sample_weight=w)


def weighted_logloss(clf, X, y, w):
    p = np.clip(clf.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(-np.average(np.where(y == 1, np.log(p), np.log(1 - p)), weights=w))


def group_acc(pred, y, g):
    return np.array([(pred[g == k] == y[g == k]).mean() if (g == k).any() else np.nan for k in range(4)])


def world_acc(ga, q):
    """Accuracy in the class-balanced world with agreement q, from the four group accuracies."""
    return 0.5 * (q * ga[1] + (1 - q) * ga[0]) + 0.5 * (q * ga[3] + (1 - q) * ga[2])


def fit_alpha(X, y, g, tr, va, alpha, C_grid=C_GRID):
    """Project rule (E3/E8): train with w(alpha), choose C by validation log loss in world p_alpha."""
    p_hat = (g[tr] % 2).mean()
    pa = p_hat - alpha * (p_hat - 0.5)
    w = alpha_weights(g[tr], alpha)
    wva = world_weights(g[va], max(pa, 0.0))
    best = None
    for C in C_grid:
        clf = logreg(X[tr], y[tr], w, C)
        ll = weighted_logloss(clf, X[va], y[va], wva)
        if best is None or ll < best[0]:
            best = (ll, C, clf)
    return best[2], best[1]


def residual_p_eff(clf, X, y, agree, w):
    """Residual-weighted training agreement sum_{A=Y} w r / sum w r (see d_toy_highdim.py)."""
    r = np.abs(y - clf.predict_proba(X)[:, 1])
    return float((w * r)[agree == 1].sum() / (w * r).sum())


def crossing(xs, f):
    """First x where f changes sign from positive to non-positive (linear interpolation)."""
    xs, f = np.asarray(xs, float), np.asarray(f, float)
    for i in range(len(f) - 1):
        if f[i] > 0 >= f[i + 1]:
            return float(xs[i] + f[i] / (f[i] - f[i + 1]) * (xs[i + 1] - xs[i]))
    return np.nan


def t_ci(x):
    """Mean and 95% t-interval half-width over seeds."""
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
