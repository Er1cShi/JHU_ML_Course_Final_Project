"""D (real data): why is the best dial above alpha* on Waterbirds / CelebA?

E8 protocol (class-balanced training set, p = 0.95, frozen features + L2 logistic regression).
For every (seed, training-size fraction, alpha, C) we store the four test-group accuracies and the
residual-weighted training agreement p_eff (label-free; see d_toy_highdim.py). Summaries:
  fixedC : per fixed C, the alpha where the test worlds cross and the alpha where p_eff = 1/2
  nsweep : the same with C selected by the project's rule, for training fractions 0.25 / 0.5 / 1
  best   : best alpha per q vs alpha*, for the selected-C rule
Backbones (resnet50 / clip / dinov2) are swapped with --backbone.

    python src/d_real_ablation.py waterbirds --backbone resnet50
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import feats as F

SEEDS = tuple(range(5))
FRACS = (0.25, 0.5, 1.0)
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


def oof_p_eff(X, y, agree, g, w, C, k=5, seed=0):
    """Cross-fitted p_eff: residuals of each training point from a fit that did not see it
    (K folds stratified by group). Uses only training labels and groups, like p_eff."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for j in range(4):
        idx = rng.permutation(np.where(g == j)[0])
        fold[idx] = np.arange(len(idx)) % k
    r = np.empty(len(y))
    for f in range(k):
        m = fold == f
        clf = F.logreg(X[~m], y[~m], w[~m], C)
        r[m] = np.abs(y[m] - clf.predict_proba(X[m])[:, 1])
    return float((w * r)[agree == 1].sum() / (w * r).sum())



def one(X, y, agree, g, split, dataset, seed, frac, cv=0):
    rng = np.random.default_rng([seed, 303, int(frac * 100)])
    tr = F.protocol_train(dataset, y, agree, split, rng, frac)
    va, te = np.where(split == 1)[0], np.where(split == 2)[0]
    p_hat = agree[tr].mean()
    rows = []
    for alpha in F.ALPHAS:
        w = F.alpha_weights(g[tr], alpha)
        pa = p_hat - alpha * (p_hat - 0.5)
        wva = F.world_weights(g[va], max(pa, 0.0))
        for C in C_GRID:
            clf = F.logreg(X[tr], y[tr], w, C)
            ga = F.group_acc(clf.predict(X[te]), y[te], g[te])
            gv = F.group_acc(clf.predict(X[va]), y[va], g[va])
            rows.append({"seed": seed, "frac": frac, "n_train": len(tr), "alpha": alpha, "C": C,
                         "val_ll": F.weighted_logloss(clf, X[va], y[va], wva),
                         "p_eff": F.residual_p_eff(clf, X[tr], y[tr], agree[tr], w),
                         "p_eff_cv": (oof_p_eff(X[tr], y[tr], agree[tr], g[tr], w, C, cv, seed)
                                      if cv and frac == 1.0 else np.nan),
                         "train_minority_acc": float((clf.predict(X[tr]) == y[tr])[agree[tr] == 0].mean()),
                         **{f"acc_g{k}": ga[k] for k in range(4)},
                         **{f"val_acc_g{k}": gv[k] for k in range(4)}})
    return rows


def curve_summary(m):
    gap = 0.5 * (m.acc_g1 + m.acc_g3) - 0.5 * (m.acc_g0 + m.acc_g2)
    gap_val = 0.5 * (m.val_acc_g1 + m.val_acc_g3) - 0.5 * (m.val_acc_g0 + m.val_acc_g2)
    row = {"crossing": F.crossing(m.alpha, gap), "alpha_peff_half": F.crossing(m.alpha, m.p_eff - 0.5),
           "crossing_val": F.crossing(m.alpha, gap_val),
           "alpha_peff_cv_half": F.crossing(m.alpha, m.p_eff_cv - 0.5) if m.p_eff_cv.notna().all() else np.nan,
           "train_minority_acc_a1": float(m.loc[m.alpha == 1, "train_minority_acc"].iloc[0])}
    for q in F.QS:
        acc = F.world_acc([m.acc_g0, m.acc_g1, m.acc_g2, m.acc_g3], q)
        a_star = (F.P - q) / (F.P - 0.5)
        row[f"best_alpha_q{q}"] = float(m.alpha.values[np.argmax(acc.values)])
        row[f"loss_at_alpha_star_q{q}"] = float(acc.max() - np.interp(a_star, m.alpha, acc))
    return row


def summarize(df):
    full = df[df.frac == 1.0]
    fixed = []
    for C, t in full.groupby("C"):
        fixed.append({"C": C, **curve_summary(t.groupby("alpha").mean(numeric_only=True).reset_index())})
    sel = df.loc[df.groupby(["frac", "seed", "alpha"]).val_ll.idxmin()]
    ns = []
    for frac, t in sel.groupby("frac"):
        ns.append({"frac": frac, "n_train": int(t.n_train.iloc[0]),
                   "C_mode_at_alpha1": t[t.alpha == 1].C.mode().iloc[0],
                   **curve_summary(t.groupby("alpha").mean(numeric_only=True).reset_index())})
    return pd.DataFrame(fixed), pd.DataFrame(ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["waterbirds", "celeba"])
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--fracs", default="0.25,0.5,1.0")
    ap.add_argument("--cv", type=int, default=0, help="K for the cross-fitted p_eff (0 = off)")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    t0 = time.time()
    X, y, place, agree, g, split = F.load(a.dataset, a.backbone)
    fracs = tuple(float(f) for f in a.fracs.split(","))
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(X, y, agree, g, split, a.dataset, s, f, a.cv)
                                         for f in fracs for s in SEEDS)
    df = pd.DataFrame([r for rows in res for r in rows])
    tag = f"{a.dataset}_{a.backbone}"
    if a.cv:
        tag += f"_cv{a.cv}"
    df.to_csv(F.ROOT / "results" / f"d_real_{tag}.csv", index=False)
    fixed, ns = summarize(df)
    fixed.to_csv(F.ROOT / "results" / f"d_real_{tag}_fixedC_summary.csv", index=False)
    ns.to_csv(F.ROOT / "results" / f"d_real_{tag}_nsweep_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(fixed.round(3).to_string(index=False))
    print(ns.round(3).to_string(index=False))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
