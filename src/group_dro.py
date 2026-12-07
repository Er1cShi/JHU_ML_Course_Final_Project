"""E7: Group DRO baseline (Sagawa et al., 2020) for the linear logistic model.

Objective (per C):  min_theta  max_g  Rhat_g(theta) + ||w||^2 / (2 C n),
where Rhat_g is the mean logistic loss in group g = (Y, A). We use the online
algorithm of Sagawa et al. in full-batch form: exponentiated-gradient ascent on
the group weights q, gradient descent on theta for the q-weighted loss.
C is chosen from the same grid as the other methods by the worst-group
validation log loss (the quantity Group DRO targets).

Prediction: in the population, the majority-group loss decreases and the
minority-group loss increases in the shortcut coefficient, and they are equal
when it is zero, so the minimax solution ignores x_z: Group DRO should land at
the group-balanced point (alpha = 1), Phi(1) = 0.841 in every environment.

Usage:  python src/group_dro.py      -> results/e7_group_dro.csv, results/e7_summary.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import N_TRAIN, P_TRAIN, SEEDS, make_test_envs, make_train_val
from metrics import evaluate
from models import C_GRID
from theory import Phi

ROOT = Path(__file__).resolve().parents[1]
ENV_P = {"no_corr": 0.5, "reversed": 0.1}
ETA_Q = 0.01      # step size for the group weights (Sagawa et al. use 0.01)
LR = 0.5          # step size for theta (standardized features, full batch)
N_ITER = 3000


def _softplus(z):
    return np.logaddexp(0.0, z)


class GroupDRO:
    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y, g, n_groups: int = 4):
        self.mu, self.sd = X.mean(0), X.std(0)
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        Zb = np.column_stack([Z, np.ones(n)])
        theta = np.zeros(d + 1)
        q = np.ones(n_groups) / n_groups
        masks = [g == k for k in range(n_groups)]
        sizes = np.array([m.sum() for m in masks], dtype=float)
        lam = 1.0 / (self.C * n)
        for _ in range(N_ITER):
            m = y * (Zb @ theta)
            loss_i = _softplus(-m)
            L = np.array([loss_i[mk].mean() for mk in masks])
            q = q * np.exp(ETA_Q * L)
            q /= q.sum()
            # gradient of sum_g q_g * mean_{i in g} loss_i
            w_i = np.zeros(n)
            for k, mk in enumerate(masks):
                w_i[mk] = q[k] / sizes[k]
            s = -y / (1.0 + np.exp(m))            # d loss_i / d margin-score
            grad = Zb.T @ (w_i * s)
            grad[:d] += lam * theta[:d]
            theta -= LR * grad
        self.theta, self.q, self.group_loss = theta, q, L
        return self

    def predict_proba(self, X):
        Z = (X - self.mu) / self.sd
        return 1.0 / (1.0 + np.exp(-(Z @ self.theta[:-1] + self.theta[-1])))

    def raw_coef(self):
        return self.theta[:-1] / self.sd


def worst_group_logloss(model, d) -> float:
    p = np.clip(model.predict_proba(d.X), 1e-12, 1 - 1e-12)
    ll = -np.where(d.y > 0, np.log(p), np.log(1 - p))
    return max(ll[d.group == k].mean() for k in range(4))


def run(p_list=P_TRAIN, n_list=N_TRAIN, seeds=SEEDS):
    rows = []
    for p in p_list:
        for seed in seeds:
            pool, val, _ = make_train_val(p, seed)
            tests = make_test_envs(p, seed)
            for n in n_list:
                tr = pool.subset(n)
                best = None
                for C in C_GRID:
                    m = GroupDRO(C).fit(tr.X, tr.y, tr.group)
                    v = worst_group_logloss(m, val)
                    if best is None or v < best[0]:
                        best = (v, m)
                v, m = best
                bs, bz = m.raw_coef()
                for env, d in tests.items():
                    rows.append({"p_train": p, "n": n, "seed": seed, "method": "group_dro", "env": env,
                                 "C": m.C, "val_worst_group_logloss": v, "raw_xs": bs, "raw_xz": bz,
                                 "train_group_loss_gap": float(m.group_loss.max() - m.group_loss.min()),
                                 **evaluate(m, d), "theory_acc": Phi(1.0)})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df = run()
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "e7_group_dro.csv", index=False)
    s = (df.groupby(["p_train", "n", "env"])
           .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), wga_mean=("worst_group_acc", "mean"),
                raw_xz=("raw_xz", "mean"), C_median=("C", "median")).reset_index())
    s["theory_acc"] = Phi(1.0)
    s.to_csv(ROOT / "results" / "e7_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(s.round(4).to_string(index=False))
    err = (s.acc_mean - s.theory_acc).abs()
    print(f"mean |acc - Phi(1)| = {err.mean():.4f}, max = {err.max():.4f}; elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
