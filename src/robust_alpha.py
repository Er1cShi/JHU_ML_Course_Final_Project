"""E6: choosing alpha when the test correlation is only known to lie in an interval.

Theory (Corollary 2 in the report). For the rule h_r (training environment r = p_alpha),
Acc(r, q) is linear in q, so its worst case over q in [q_lo, q_hi] is at an endpoint, and
    Acc(r, q_hi) - Acc(r, q_lo) = (q_hi - q_lo) (Phi(1 + c_r/2) - Phi(1 - c_r/2))
has the sign of r - 1/2. Acc(r, q) is unimodal in r with its maximum at r = q. Hence the
worst-case accuracy is maximized at
    r* = clip(1/2, q_lo, q_hi),   alpha_mm = (p - r*) / (p - 1/2),
with value Acc(r*, r*): group balancing (alpha = 1) is minimax exactly when the interval contains 1/2.

Experiment: p = 0.95, n = 8000, alpha on a fine grid, 10 seeds; each model is tested at every
interval endpoint, and the worst case over the two endpoints is compared with the theory.

Usage:  python src/robust_alpha.py      -> results/e6_robust.csv, results/e6_summary.csv
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import make_train_val, sample, _rng, _TEST, N_TEST
from metrics import evaluate
from models import fit_select
from theory import Phi, acc_linear, acc_sign_approx, alpha_max, linear_population_coef, p_alpha

ROOT = Path(__file__).resolve().parents[1]
P = 0.95
N = 8000
SEEDS = tuple(range(10))
INTERVALS = {"reversed [0.1, 0.4]": (0.1, 0.4), "unknown sign [0.3, 0.7]": (0.3, 0.7),
             "stays positive [0.7, 0.95]": (0.7, 0.95)}
ALPHAS = tuple(np.round(np.arange(0.0, 2.1001, 0.1), 2))


def r_star(q_lo: float, q_hi: float) -> float:
    return min(max(0.5, q_lo), q_hi)


def alpha_minimax(p: float, q_lo: float, q_hi: float) -> float:
    return (p - r_star(q_lo, q_hi)) / (p - 0.5)


def worst_case_sign(r: float, q_lo: float, q_hi: float) -> float:
    return min(acc_sign_approx(r, q_lo), acc_sign_approx(r, q_hi))


def run():
    qs = sorted({q for iv in INTERVALS.values() for q in iv})
    alphas = sorted(set(ALPHAS) | {round(alpha_minimax(P, *iv), 4) for iv in INTERVALS.values()})
    rows = []
    for seed in SEEDS:
        pool, val, _ = make_train_val(P, seed)
        train = pool.subset(N)
        tests = {q: sample(N_TEST, q, _rng(seed, q, _TEST, 7)) for q in qs}
        for a in alphas:
            model, _ = fit_select("erm", train, val, alpha=a, weighted_val=True)
            for q, d in tests.items():
                rows.append({"seed": seed, "alpha": a, "p_alpha": p_alpha(P, a), "q": q, "C": model.C,
                             "acc": evaluate(model, d)["acc"]})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    pop = {}
    for (seed, a), g in df.groupby(["seed", "alpha"]):
        acc = dict(zip(g.q, g.acc))
        for name, (lo, hi) in INTERVALS.items():
            out.append({"interval": name, "q_lo": lo, "q_hi": hi, "seed": seed, "alpha": a,
                        "worst": min(acc[lo], acc[hi])})
    s = pd.DataFrame(out).groupby(["interval", "q_lo", "q_hi", "alpha"]).worst.agg(["mean", "std"]).reset_index()
    th = []
    for _, r in s.iterrows():
        pa = p_alpha(P, r.alpha)
        key = round(pa, 6)
        if key not in pop:
            pop[key] = linear_population_coef(pa, n_mc=400_000) if 1e-3 < pa < 1 - 1e-3 else None
        b = pop[key]
        th.append(min(acc_linear(*b, r.q_lo), acc_linear(*b, r.q_hi)) if b is not None else np.nan)
    s["theory_linear"] = th
    s["theory_sign"] = [worst_case_sign(max(p_alpha(P, a), 1e-6), lo, hi)
                        for a, lo, hi in zip(s.alpha, s.q_lo, s.q_hi)]
    return s


def main():
    t0 = time.time()
    df = run()
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "e6_robust.csv", index=False)
    s = summarize(df)
    s.to_csv(ROOT / "results" / "e6_summary.csv", index=False)
    for name, (lo, hi) in INTERVALS.items():
        t = s[s.interval == name]
        best = t.loc[t["mean"].idxmax()]
        am = alpha_minimax(P, lo, hi)
        at = lambda a: t.loc[(t.alpha - a).abs().idxmin()]
        print(f"{name}: theory alpha_mm={am:.3f} value={acc_sign_approx(r_star(lo, hi), r_star(lo, hi)):.3f} | "
              f"measured best alpha={best.alpha:.2f} worst={best['mean']:.3f} | at alpha_mm {at(am)['mean']:.3f}, "
              f"GB {at(1.0)['mean']:.3f}, ERM {at(0.0)['mean']:.3f}")
    err = (s["mean"] - s.theory_linear).abs()
    print(f"mean |measured - theory_linear| = {err.mean():.4f}, max = {err.max():.4f}; elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
