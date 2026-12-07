"""E8b: Group DRO on Waterbirds (same frozen ResNet-50 features and training sets as E8).

Objective (per C): min_theta max_g  Rhat_g(theta) + ||w||^2 / (2 C n), over the four (Y, A) groups.
With 2048-d features, plain full-batch gradient steps (as in src/group_dro.py) are badly conditioned,
so we use the same min-max game with an exact inner step: for the current group weights q we fit the
q-weighted logistic regression with L-BFGS (warm-started), then update q by exponentiated gradient on
the group training losses, q_g <- q_g exp(eta L_g). Outer iterations: 25, eta = 2. C is chosen by the
worst-group validation log loss, the quantity Group DRO targets.

Usage:  python src/waterbirds_dro.py    -> results/e8_group_dro.csv, results/e8_group_dro_summary.csv
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from waterbirds import P, QS, SEEDS, acc_world, balanced_train, group_of, load

ROOT = Path(__file__).resolve().parents[1]
C_GRID = (0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01)
N_OUTER = 25
ETA = 2.0


def group_logloss(clf, X, y, g):
    p = np.clip(clf.predict_proba(X)[:, 1].astype(np.float64), 1e-12, 1 - 1e-12)
    ll = -np.where(y == 1, np.log(p), np.log(1 - p))
    return np.array([ll[g == k].mean() for k in range(4)])


def fit_dro(X, y, g, C):
    n = len(y)
    sizes = np.bincount(g, minlength=4).astype(float)
    q = np.ones(4) / 4
    clf = LogisticRegression(C=C, max_iter=500, warm_start=True)
    for _ in range(N_OUTER):
        w = q[g] / sizes[g] * n            # weights sum to n, group g gets total mass q_g n
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X, y, sample_weight=w)
        L = group_logloss(clf, X, y, g)
        q = q * np.exp(ETA * L)
        q /= q.sum()
    return clf, q


def run():
    X, y, agree, split = load()
    g = group_of(y, agree)
    tr_all, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    Xs = StandardScaler().fit(X[tr_all]).transform(X)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr = balanced_train(y, agree, tr_all, rng)
        best = None
        for C in C_GRID:
            clf, q = fit_dro(Xs[tr], y[tr], g[tr], C)
            v = group_logloss(clf, Xs[va], y[va], g[va]).max()
            if best is None or v < best[0]:
                best = (v, C, clf, q)
        v, C, clf, q = best
        pred = clf.predict(Xs[te])
        for qt in QS:
            acc, ga = acc_world(pred, y[te], g[te], qt)
            rows.append({"seed": seed, "method": "group_dro", "C": C, "q": qt, "acc": acc,
                         "worst_group": ga.min(), "val_worst_group_logloss": v,
                         "q_final": " ".join(f"{x:.3f}" for x in q)})
        print(f"seed {seed} done (C={C})", flush=True)
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df = run()
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "e8_group_dro.csv", index=False)
    s = df.groupby("q").agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                            worst_group=("worst_group", "mean")).reset_index()
    e8 = pd.read_csv(ROOT / "results" / "e8_summary.csv")
    s = s.merge(e8[["q", "acc_alpha0", "acc_alpha1", "acc_at_pred", "alpha_best", "acc_best"]], on="q")
    s.to_csv(ROOT / "results" / "e8_group_dro_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(s.round(3).to_string(index=False))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
