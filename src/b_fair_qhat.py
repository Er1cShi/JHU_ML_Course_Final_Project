"""B: a fair version of E9. q is estimated on an unlabeled adaptation set that is disjoint from
the set the accuracy is measured on.

Per seed: the E8 training set (class-balanced, p = 0.95), and the official test split cut in two
halves, stratified by (y, a) group: the ADAPTATION half (labels never used) and the EVAL half.
For each target world q and adaptation-sample size m:
  1. draw m unlabeled adaptation images in world-q proportions (sampling uses the group only to
     build the shifted world, as in E9; the estimator never sees y or a of these images),
  2. q_hat from estimate_q.py's estimator (group-balanced f, attribute classifier on train),
  3. train at alpha_hat = (p - q_hat)/(p - 1/2) and evaluate on the EVAL half in world q.
Compared: ERM (alpha 0), GB (alpha 1), alpha(q_hat), oracle alpha*(q) (upper bound). All use the
project's C rule (alpha-weighted validation log loss).

CIs: hierarchical bootstrap (resample seeds, then eval images within each group), 2000 reps,
for the paired gains alpha(q_hat) - GB and oracle - alpha(q_hat).

    python src/b_fair_qhat.py waterbirds|celeba
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import feats as F

SEEDS = tuple(range(10))
MS = (100, 500, 2000)
N_BOOT = 2000


def split_test(te, g, rng):
    adapt, ev = [], []
    for k in range(4):
        idx = rng.permutation(te[g[te] == k])
        adapt.append(idx[: len(idx) // 2]); ev.append(idx[len(idx) // 2:])
    return np.concatenate(adapt), np.concatenate(ev)


def run(dataset, backbone):
    X, y, place, agree, g, split = F.load(dataset, backbone)
    tr0, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    att = F.logreg(X[tr0], place[tr0], None, 0.01)
    ahat = att.predict(X)
    rows, preds = [], {}
    for seed in SEEDS:
        t0 = time.time()
        rng = np.random.default_rng([seed, 202])
        tr = F.protocol_train(dataset, y, agree, split, rng)
        adapt, ev = split_test(te, g, rng)
        p_hat = agree[tr].mean()
        amax = 2 * p_hat / (2 * p_hat - 1) - 1e-3
        cache = {}

        def model(alpha):
            key = round(float(alpha), 3)
            if key not in cache:
                clf, C = F.fit_alpha(X, y, g, tr, va, key)
                cache[key] = (clf.predict(X[ev]) == y[ev]).astype(np.int8)
            return key, cache[key]

        f, _ = F.fit_alpha(X, y, g, tr, va, 1.0)
        hit = f.predict(X) == ahat
        rate = lambda idx, m: 0.5 * sum(hit[idx][(y[idx] == c) & m[idx]].mean() for c in (0, 1))
        a, b = rate(va, agree == 1), rate(va, agree == 0)
        ad_g = [adapt[g[adapt] == k] for k in range(4)]
        for q in F.QS:
            probs = np.array([(1 - q) / 2, q / 2, (1 - q) / 2, q / 2])
            a_star = float(np.clip((p_hat - q) / (p_hat - 0.5), 0, amax))
            for m in MS:
                urng = np.random.default_rng([seed, int(q * 100), m, 33])
                cnt = urng.multinomial(m, probs)
                U = np.concatenate([urng.choice(ad_g[k], cnt[k], replace=cnt[k] > len(ad_g[k])) for k in range(4)])
                r = hit[U].mean()
                q_hat = float(np.clip((r - b) / (a - b), 0, 1))
                a_hat = float(np.clip((p_hat - q_hat) / (p_hat - 0.5), 0, amax))
                for name, al in (("erm", 0.0), ("gb", 1.0), ("alpha_qhat", a_hat), ("oracle", a_star)):
                    key, correct = model(al)
                    preds[(seed, key)] = correct
                    ga = np.array([correct[g[ev] == k].mean() for k in range(4)])
                    rows.append({"dataset": dataset, "seed": seed, "q": q, "m": m, "method": name,
                                 "alpha": key, "q_hat": q_hat, "acc": F.world_acc(ga, q), "a": a, "b": b})
        print(f"{dataset} seed {seed}: {time.time() - t0:.0f}s, {len(cache)} fits", flush=True)
        preds[(seed, "ev_groups")] = g[ev]
    return pd.DataFrame(rows), preds


def bootstrap(df, preds, rng, n_boot=N_BOOT):
    """Hierarchical bootstrap CIs for paired gains, per (q, m)."""
    out = []
    piv = df.pivot_table(index=["seed", "q", "m"], columns="method", values="alpha").reset_index()
    for (q, m), t in piv.groupby(["q", "m"]):
        seeds = t.seed.values
        g1 = {"hat_minus_gb": [], "oracle_minus_hat": [], "hat_minus_erm": []}
        for _ in range(n_boot):
            ss = rng.choice(len(seeds), len(seeds), replace=True)
            vals = {k: [] for k in g1}
            for i in ss:
                row = t.iloc[i]
                ge = preds[(row.seed, "ev_groups")]
                # resample eval images within each group (same draw for all methods: paired)
                idx = [rng.choice(np.where(ge == k)[0], (ge == k).sum(), replace=True) for k in range(4)]
                acc = {}
                for meth in ("erm", "gb", "alpha_qhat", "oracle"):
                    c = preds[(row.seed, row[meth])]
                    acc[meth] = F.world_acc(np.array([c[ix].mean() for ix in idx]), q)
                vals["hat_minus_gb"].append(acc["alpha_qhat"] - acc["gb"])
                vals["oracle_minus_hat"].append(acc["oracle"] - acc["alpha_qhat"])
                vals["hat_minus_erm"].append(acc["alpha_qhat"] - acc["erm"])
            for k in g1:
                g1[k].append(np.mean(vals[k]))
        rec = {"q": q, "m": m}
        for k, v in g1.items():
            rec[f"{k}_lo"], rec[f"{k}_hi"] = np.percentile(v, [2.5, 97.5])
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["waterbirds", "celeba"])
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    df, preds = run(a.dataset, a.backbone)
    tag = f"{a.dataset}_{a.backbone}"
    df.to_csv(F.ROOT / "results" / f"b_fair_qhat_{tag}.csv", index=False)
    mean = df.pivot_table(index=["q", "m"], columns="method", values="acc", aggfunc="mean").reset_index()
    qh = df[df.method == "alpha_qhat"].groupby(["q", "m"]).agg(q_hat=("q_hat", "mean"), q_hat_sd=("q_hat", "std"),
                                                                alpha_hat=("alpha", "mean")).reset_index()
    ci = bootstrap(df, preds, np.random.default_rng(0), a.boot)
    s = mean.merge(qh, on=["q", "m"]).merge(ci, on=["q", "m"])
    s["hat_minus_gb"] = s.alpha_qhat - s.gb
    s["oracle_minus_hat"] = s.oracle - s.alpha_qhat
    s.to_csv(F.ROOT / "results" / f"b_fair_qhat_{tag}_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
