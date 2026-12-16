"""D (toy): why does the best dial on real data sit above alpha* = (p - q) / (p - 1/2)?

Hypothesis: with many feature dimensions and few minority examples (Waterbirds: 56 per class),
the weighted logistic model can fit the minority training examples through directions that are
pure noise. Fitted examples have small residuals, so they push the solution less than their
weight says, and the realised training world is closer to p than the nominal p_alpha. A larger
alpha is then needed to reach a given world, and the alpha at which all test worlds tie
("crossing", 1 in the 2-d theory) moves above 1.

Model: the 2-d model of the report (X_s = Y + N(0,1), X_z = A + 0.2 N(0,1)) plus d nuisance
features N(0, 1) that carry no signal. Training set mirrors Waterbirds: 1113 examples per class,
p = 0.95. C is chosen by alpha-weighted validation log loss (as in E8), and we also keep every C.

Residual-weighted agreement (label-free diagnostic, computed on the training set):
    p_eff = sum_{A=Y} w_i r_i / sum_i w_i r_i,   r_i = |y_i - P(y=1 | x_i)|.
The logistic stationarity condition sum_i w_i (y_i - sigma_i) x_i = beta / C says the fitted
model is driven by w_i r_i, not by w_i, so p_eff is the world the fit actually "sees".

    python src/d_toy_highdim.py     -> results/d_toy_highdim.csv (+ _summary.csv)
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
P = 0.95
N_PER_CLASS = 1113
N_VAL = 2000
N_TEST_PER_GROUP = 5000
DIMS = (0, 64, 512, 2048)
ALPHAS = tuple(np.round(np.arange(0.0, 2.1001, 0.1), 2))
C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.1, 1.0)
QS = (0.95, 0.8, 0.5, 0.3, 0.1)
SEEDS = tuple(range(5))


def draw(rng, y, a, d):
    xs = y + rng.standard_normal(len(y))
    xz = a + 0.2 * rng.standard_normal(len(y))
    return np.column_stack([xs, xz, rng.standard_normal((len(y), d))])


def train_set(rng, d, n_per_class=N_PER_CLASS):
    y = np.repeat([0, 1], n_per_class)
    n_dis = int(round((1 - P) * n_per_class))
    agree = np.ones(len(y), int)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        agree[idx[:n_dis]] = 0
    a = np.where(agree == 1, y, 1 - y)
    return draw(rng, 2 * y - 1, 2 * a - 1, d), y, agree


def val_set(rng, d):
    y = rng.integers(0, 2, N_VAL)
    agree = (rng.random(N_VAL) < P).astype(int)
    a = np.where(agree == 1, y, 1 - y)
    return draw(rng, 2 * y - 1, 2 * a - 1, d), y, agree


def test_groups(rng, d):
    out = []
    for g in range(4):           # g = 2 y + agree, as in waterbirds.py
        y, ag = g // 2, g % 2
        yy = np.full(N_TEST_PER_GROUP, y)
        a = yy if ag else 1 - yy
        out.append((draw(rng, 2 * yy - 1, 2 * a - 1, d), yy))
    return out


def alpha_weights(g, alpha):
    cnt = np.bincount(g, minlength=4).astype(float)
    return (1 - alpha) + alpha * len(g) / (4 * cnt[g])


def world_weights(g, r):
    cnt = np.bincount(g, minlength=4).astype(float)
    target = np.array([(1 - r) / 2, r / 2, (1 - r) / 2, r / 2])
    return target[g] / cnt[g] * len(g)


def one(d, seed, n_per_class=N_PER_CLASS, c_grid=C_GRID):
    rng = np.random.default_rng([seed, d, 7])
    Xtr, ytr, atr = train_set(rng, d, n_per_class)
    Xva, yva, ava = val_set(rng, d)
    tg = test_groups(rng, d)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    Z = lambda X: (X - mu) / sd
    Xtr, Xva = Z(Xtr), Z(Xva)
    tg = [(Z(X), y) for X, y in tg]
    gtr, gva = 2 * ytr + atr, 2 * yva + ava
    p_hat = atr.mean()
    rows = []
    for alpha in ALPHAS:
        w = alpha_weights(gtr, alpha)
        pa = p_hat - alpha * (p_hat - 0.5)
        wva = world_weights(gva, pa)
        for C in c_grid:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr, sample_weight=w)
            pv = np.clip(clf.predict_proba(Xva)[:, 1], 1e-12, 1 - 1e-12)
            vll = -np.average(np.where(yva == 1, np.log(pv), np.log(1 - pv)), weights=wva)
            ptr = clf.predict_proba(Xtr)[:, 1]
            r = np.abs(ytr - ptr)
            p_eff = (w * r)[atr == 1].sum() / (w * r).sum()
            gacc = [float((clf.predict(X) == y).mean()) for X, y in tg]
            tr_min_acc = float((clf.predict(Xtr)[atr == 0] == ytr[atr == 0]).mean())
            rows.append({"d": d, "n_per_class": n_per_class, "seed": seed, "alpha": alpha, "C": C, "p_alpha": pa, "p_eff": p_eff,
                         "val_ll": vll, "train_minority_acc": tr_min_acc,
                         "acc_g0": gacc[0], "acc_g1": gacc[1], "acc_g2": gacc[2], "acc_g3": gacc[3]})
    return rows


def world_acc(df, q):
    return 0.5 * (q * df.acc_g1 + (1 - q) * df.acc_g0) + 0.5 * (q * df.acc_g3 + (1 - q) * df.acc_g2)


def crossing(alpha, gap):
    """First alpha where (agree-group acc - disagree-group acc) changes sign (linear interpolation)."""
    alpha, gap = np.asarray(alpha), np.asarray(gap)
    for i in range(len(gap) - 1):
        if gap[i] > 0 >= gap[i + 1]:
            return float(alpha[i] + gap[i] / (gap[i] - gap[i + 1]) * (alpha[i + 1] - alpha[i]))
    return np.nan


def summarize(df):
    """Per (d, C-rule): best alpha per q (on mean curves), crossing alpha, and the alpha where p_eff = 1/2."""
    df = df.copy()
    df["gap"] = 0.5 * (df.acc_g1 + df.acc_g3) - 0.5 * (df.acc_g0 + df.acc_g2)
    sel = df.loc[df.groupby(["d", "seed", "alpha"]).val_ll.idxmin()].assign(rule="selected")
    fixed = df.assign(rule=lambda t: "C=" + t.C.astype(str))
    out = []
    for (d, rule), t in pd.concat([sel, fixed]).groupby(["d", "rule"]):
        m = t.groupby("alpha").mean(numeric_only=True).reset_index()
        row = {"d": d, "rule": rule, "crossing": crossing(m.alpha, m.gap),
               "alpha_peff_half": crossing(m.alpha, m.p_eff - 0.5),
               "train_minority_acc_a1": float(m.loc[m.alpha == 1, "train_minority_acc"].iloc[0])}
        for q in QS:
            acc = world_acc(m, q)
            row[f"best_alpha_q{q}"] = float(m.alpha[acc.idxmax()])
            a_star = (P - q) / (P - 0.5)
            row[f"loss_at_alpha_star_q{q}"] = float(acc.max() - np.interp(a_star, m.alpha, acc))
            # corrected rule (label-free): rescale the dial so that alpha = 1 maps to the alpha where the
            # residual-weighted training agreement is 1/2, i.e. p_alpha -> p - (alpha / a_cross)(p - 1/2)
            a_corr = float(np.clip(a_star * row["alpha_peff_half"], 0, max(ALPHAS)))
            row[f"alpha_corr_q{q}"] = a_corr
            row[f"loss_at_alpha_corr_q{q}"] = (float(acc.max() - np.interp(a_corr, m.alpha, acc))
                                               if np.isfinite(a_corr) else np.nan)
        out.append(row)
    return pd.DataFrame(out)


def main():
    import sys
    t0 = time.time()
    if "--n-sweep" in sys.argv:
        ns = (278, 556, 1113, 2226, 4452)
        res = Parallel(n_jobs=-1, verbose=5)(delayed(one)(512, s, n) for n in ns for s in SEEDS)
        df = pd.DataFrame([r for rows in res for r in rows])
        df.to_csv(ROOT / "results" / "d_toy_nsweep.csv", index=False)
        out = []
        for n, t in df.groupby("n_per_class"):
            s = summarize(t.drop(columns="n_per_class"))
            out.append(s[s.rule == "selected"].assign(n_per_class=n))
        s = pd.concat(out)
        s.to_csv(ROOT / "results" / "d_toy_nsweep_summary.csv", index=False)
        print(s[["n_per_class", "crossing", "alpha_peff_half", "train_minority_acc_a1"]].round(3).to_string(index=False))
        return
    if "--summary" in sys.argv:
        s = summarize(pd.read_csv(ROOT / "results" / "d_toy_highdim.csv"))
        s.to_csv(ROOT / "results" / "d_toy_highdim_summary.csv", index=False)
        pd.set_option("display.width", 250)
        print(s.round(3).to_string(index=False))
        return
    jobs = [(d, s) for d in DIMS for s in SEEDS]
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one)(d, s) for d, s in jobs)
    df = pd.DataFrame([r for rows in res for r in rows])
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "d_toy_highdim.csv", index=False)
    s = summarize(df)
    s.to_csv(ROOT / "results" / "d_toy_highdim_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
