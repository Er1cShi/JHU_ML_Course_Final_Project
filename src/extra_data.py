"""E10: add shortcut-free data (p = 0.5) to the p = 0.95 training set.

Mixing n examples from p and m examples from 1/2 gives an environment with
p_mix = p - (m/(n+m)) (p - 1/2), i.e. the reweighting dial at alpha = m/(n+m)
(Proposition 2). Plain ERM is trained on the mixture; validation comes from the
same mixture. Output: results/e10_extra_data.csv and e10_summary.csv.

    python src/extra_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data import SEEDS, Dataset, make_test_envs, make_train_val, sample
from metrics import evaluate
from models import fit_select
from theory import acc_linear, linear_population_coef

ROOT = Path(__file__).resolve().parents[1]
P, N = 0.95, 2000
RATIOS = (0.0, 0.25, 1.0, 4.0, 16.0)
ENV_P = {"id": P, "no_corr": 0.5, "reversed": 0.1}


def concat(a: Dataset, b: Dataset) -> Dataset:
    return Dataset(np.vstack([a.X, b.X]), np.concatenate([a.y, b.y]), np.concatenate([a.a, b.a]))


def main():
    rows, pop = [], {}
    for seed in SEEDS:
        pool, val0, _ = make_train_val(P, seed)
        base = pool.subset(N)
        tests = make_test_envs(P, seed)
        rng = np.random.default_rng([seed, 50, 10])
        for r in RATIOS:
            m = int(round(r * N))
            frac = m / (N + m)
            train = concat(base, sample(m, 0.5, rng)) if m else base
            # validation from the same mixture
            mv = int(round(frac * len(val0)))
            val = concat(val0.subset(len(val0) - mv), sample(mv, 0.5, rng)) if mv else val0
            p_mix = P - frac * (P - 0.5)
            if p_mix not in pop:
                pop[p_mix] = linear_population_coef(p_mix)
            model, _ = fit_select("erm", train, val)
            for env, d in tests.items():
                rows.append({"seed": seed, "ratio": r, "m": m, "alpha_equiv": frac, "p_mix": p_mix,
                             "env": env, "C": model.C, **evaluate(model, d),
                             "theory_acc": acc_linear(*pop[p_mix], ENV_P[env])})
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/e10_extra_data.csv", index=False)
    s = df.groupby(["ratio", "alpha_equiv", "p_mix", "env"]).agg(
        acc=("acc", "mean"), sd=("acc", "std"), theory=("theory_acc", "first")).reset_index()
    s.to_csv(ROOT / "results/e10_summary.csv", index=False)
    print(s.pivot_table(index=["ratio", "alpha_equiv"], columns="env", values=["acc", "theory"]).round(3))


if __name__ == "__main__":
    main()
