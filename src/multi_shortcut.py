"""E5: two shortcuts, but only one of them is known (and reweighted).

Generative model (extends data.py with a second, independent shortcut):
    Y   ~ Uniform{-1, +1}
    Xs  = Y + N(0, 1)                         stable feature
    A1  = Y w.p. p1, else -Y;  Xz1 = A1 + 0.2 N(0, 1)   known shortcut (group labels available)
    A2  = Y w.p. p2, else -Y;  Xz2 = A2 + 0.2 N(0, 1)   hidden shortcut (no group labels)
A1 and A2 are independent given Y.

Reweighting on the (Y, A1) groups with w(alpha) = (1-alpha) + alpha * n/(4 n_g)
rescales whole (Y, A1) cells. Inside each cell the law of (Xs, A2, Xz2) is
untouched, so the reweighted distribution is exactly the environment
(p1_alpha, p2) with p1_alpha = p1 - alpha (p1 - 1/2): the known shortcut moves
along the same line as before and the hidden one does not move at all.

Usage:  python src/multi_shortcut.py            -> results/e5_multi.csv, results/e5_summary.csv
        python src/multi_shortcut.py --quick    -> one seed, printed
"""
from __future__ import annotations

import argparse
import time
import warnings
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from theory import Phi, alpha_for_target, c_p, p_alpha

ROOT = Path(__file__).resolve().parents[1]
SIGMA_Z = 0.2
SETTINGS = ((0.95, 0.80), (0.95, 0.95))   # (p1 known, p2 hidden)
N_TRAIN, N_VAL, N_TEST = 8000, 2000, 10000
SEEDS = tuple(range(10))
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
Q_FLIP = 0.1


def test_envs(p1: float, p2: float) -> dict[str, tuple[float, float]]:
    """(q1, q2) = P(A1 = Y), P(A2 = Y) at test time."""
    return {"id": (p1, p2), "A1_flipped": (Q_FLIP, p2), "A2_flipped": (p1, Q_FLIP),
            "both_flipped": (Q_FLIP, Q_FLIP), "no_corr": (0.5, 0.5)}


# ---------------------------------------------------------------- theory
def acc_bayes2(c1: float, c2: float, q1: float, q2: float) -> float:
    """Accuracy of sign(2 xs + c1 sign(xz1) + c2 sign(xz2)) in env (q1, q2).

    Condition on Y = +1 (symmetry). Given the agreement pattern (A1 = Y?, A2 = Y?),
    the rule is correct iff Xs - 1 > -1 - (+-c1 +- c2)/2.
    """
    return (q1 * q2 * Phi(1 + (c1 + c2) / 2) + q1 * (1 - q2) * Phi(1 + (c1 - c2) / 2)
            + (1 - q1) * q2 * Phi(1 + (c2 - c1) / 2) + (1 - q1) * (1 - q2) * Phi(1 - (c1 + c2) / 2))


def acc_linear2(b: np.ndarray, q1: float, q2: float) -> float:
    """Exact accuracy of sign(b0 + bs xs + b1 xz1 + b2 xz2) in env (q1, q2)."""
    b0, bs, b1, b2 = b
    sd = sqrt(bs**2 + (b1**2 + b2**2) * SIGMA_Z**2)
    acc = 0.0
    for y in (1, -1):
        for g1, w1 in ((1, q1), (-1, 1 - q1)):
            for g2, w2 in ((1, q2), (-1, 1 - q2)):
                mean = b0 + y * bs + g1 * y * b1 + g2 * y * b2
                acc += 0.5 * w1 * w2 * Phi(y * mean / sd)
    return acc


_POP: dict[tuple[float, float], np.ndarray] = {}


def linear_population_coef2(p1: float, p2: float, n_mc: int = 1_000_000) -> np.ndarray:
    """(b0, bs, b1, b2) of the population linear-logistic optimum in env (p1, p2)."""
    key = (round(p1, 6), round(p2, 6))
    if key not in _POP:
        X, y, _, _ = sample(n_mc, p1, p2, np.random.default_rng(777))
        clf = LogisticRegression(C=1e6, max_iter=2000, tol=1e-8).fit(X, y)
        _POP[key] = np.r_[clf.intercept_, clf.coef_[0]]
    return _POP[key]


# ---------------------------------------------------------------- data / fit
def sample(n: int, p1: float, p2: float, rng: np.random.Generator):
    y = rng.choice(np.array([-1, 1]), size=n)
    a1 = np.where(rng.random(n) < p1, y, -y)
    a2 = np.where(rng.random(n) < p2, y, -y)
    X = np.column_stack([y + rng.standard_normal(n), a1 + SIGMA_Z * rng.standard_normal(n),
                         a2 + SIGMA_Z * rng.standard_normal(n)])
    return X, y, a1, a2


def weights(y, a1, a2, alpha: float, joint: bool = False) -> np.ndarray:
    """w(alpha) on (Y, A1) cells; joint=True balances the 8 (Y, A1, A2) cells (oracle)."""
    g = 2 * (y > 0) + (a1 > 0)
    k = 4
    if joint:
        g = 2 * g + (a2 > 0)
        k = 8
    cnt = np.bincount(g, minlength=k)
    return (1 - alpha) + alpha * len(y) / (k * cnt[g])


def fit_select(X, y, w, Xv, yv, wv):
    sc = StandardScaler().fit(X)
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=1000, tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(sc.transform(X), y, sample_weight=w)
        ll = log_loss(yv, clf.predict_proba(sc.transform(Xv))[:, 1], labels=[-1, 1], sample_weight=wv)
        if best is None or ll < best[0]:
            best = (ll, C, sc, clf)
    _, C, sc, clf = best
    raw = clf.coef_[0] / sc.scale_
    return C, sc, clf, raw


def run(settings=SETTINGS, seeds=SEEDS):
    rows = []
    for p1, p2 in settings:
        envs = test_envs(p1, p2)
        alphas = sorted(set(ALPHAS) | {round(alpha_for_target(p1, Q_FLIP), 4)})
        for seed in seeds:
            rng = np.random.default_rng([seed, round(p1 * 100), round(p2 * 100), 5])
            X, y, a1, a2 = sample(N_TRAIN, p1, p2, rng)
            Xv, yv, a1v, a2v = sample(N_VAL, p1, p2, rng)
            tests = {e: sample(N_TEST, *q, rng) for e, q in envs.items()}
            configs = [("A1_only", a) for a in alphas] + [("joint_oracle", 1.0)]
            for method, a in configs:
                joint = method == "joint_oracle"
                w = weights(y, a1, a2, a, joint)
                wv = weights(yv, a1v, a2v, a, joint)
                C, sc, clf, raw = fit_select(X, y, w, Xv, yv, wv)
                if joint:
                    b_th, c_th = None, (0.0, 0.0)
                else:
                    pa = p_alpha(p1, a)
                    b_th = linear_population_coef2(pa, p2)
                    c_th = (c_p(pa), c_p(p2))
                for e, (Xt, yt, a1t, a2t) in tests.items():
                    pred = np.where(clf.predict_proba(sc.transform(Xt))[:, 1] >= 0.5, 1, -1)
                    q1, q2 = envs[e]
                    rows.append({
                        "p1": p1, "p2": p2, "seed": seed, "method": method, "alpha": a,
                        "p1_alpha": p_alpha(p1, a) if not joint else 0.5, "env": e, "q1": q1, "q2": q2, "C": C,
                        "raw_xs": raw[0], "raw_xz1": raw[1], "raw_xz2": raw[2],
                        "acc": float(np.mean(pred == yt)),
                        "theory_linear": acc_linear2(b_th, q1, q2) if b_th is not None else Phi(1.0),
                        "theory_bayes": acc_bayes2(*c_th, q1, q2),
                    })
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["p1", "p2", "method", "alpha", "env"])
    s = g.agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), theory_linear=("theory_linear", "first"),
              theory_bayes=("theory_bayes", "first"), raw_xz1=("raw_xz1", "mean"), raw_xz2=("raw_xz2", "mean"),
              C_median=("C", "median")).reset_index()
    s["abs_err_linear"] = (s.acc_mean - s.theory_linear).abs()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if args.quick:
        df = run(settings=SETTINGS[:1], seeds=(0,))
        pd.set_option("display.width", 200)
        print(summarize(df).round(3).to_string(index=False))
    else:
        df = run()
        (ROOT / "results").mkdir(exist_ok=True)
        df.to_csv(ROOT / "results" / "e5_multi.csv", index=False)
        s = summarize(df)
        s.to_csv(ROOT / "results" / "e5_summary.csv", index=False)
        print(f"wrote {len(df)} rows; mean |acc - theory_linear| = {s.abs_err_linear.mean():.4f}, "
              f"max = {s.abs_err_linear.max():.4f}")
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
