"""E11: choose the dial without test labels, by estimating q from unlabeled test data.

Estimator (any data whose shift only changes the group proportions, class-balanced worlds):
fix a classifier f (here the group-balanced model, alpha = 1) and an observed shortcut
attribute A_hat. On the unlabeled test sample compute r = mean[f(x) == A_hat]. Then
    r(q) = q a + (1 - q) b,   a = P(f = A_hat | A = Y),  b = P(f = A_hat | A != Y),
with a, b estimated on the labeled validation set (class-averaged). So
    q_hat = (r - b) / (a - b),   alpha_hat = clip((p - q_hat) / (p - 1/2), 0, alpha_max).

Toy:   A_hat = sign(x_z); train n = 8000 at p = 0.95; unlabeled test samples of size m;
       a fresh model is trained at alpha_hat and evaluated on 10 000 labeled test points.
Real:  Waterbirds / CelebA features as in E8/E9; A_hat comes from an attribute classifier
       (logistic regression on the same features, trained on the training split), so no
       test metadata is used. The unlabeled test sample of size m is drawn from the four test
       groups in world-q proportions. Accuracy at alpha_hat is interpolated from the
       same seed's 0.1-step alpha sweep (results/e8_waterbirds.csv, e9_celeba.csv).

    python src/estimate_q.py --toy
    python src/estimate_q.py --real waterbirds|celeba
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QS = (0.95, 0.8, 0.5, 0.3, 0.1)
MS = (100, 1000, 10000)


def class_avg_rate(hit, y, agree_mask):
    """P(hit | agree_mask) averaged over the two classes (worlds are class-balanced)."""
    return 0.5 * sum(hit[(y == c) & agree_mask].mean() for c in np.unique(y))


# ------------------------------------------------------------------ toy
def run_toy():
    from data import SEEDS, Dataset, make_test_envs, make_train_val, sample
    from metrics import evaluate
    from models import fit_select
    from theory import alpha_for_target, alpha_max, q_from_agreement, regret_sign

    P = 0.95
    rows = []
    for seed in SEEDS:
        pool, val, _ = make_train_val(P, seed)
        tr = pool.subset(8000)
        p_hat = float((tr.a == tr.y).mean())
        amax = alpha_max(p_hat) - 1e-3
        f, _ = fit_select("erm", tr, val, alpha=1.0, weighted_val=True)
        pv = np.where(f.predict_proba(val.X) >= 0.5, 1, -1)
        ahat_v = np.sign(val.X[:, 1])
        hit = pv == ahat_v
        a = class_avg_rate(hit, val.y, val.a == val.y)
        b = class_avg_rate(hit, val.y, val.a != val.y)
        cache = {}

        def acc_at(alpha, test):
            key = round(alpha, 4)
            if key not in cache:
                cache[key] = fit_select("erm", tr, val, alpha=alpha, weighted_val=True)[0]
            return evaluate(cache[key], test)["acc"]

        for q in QS:
            rng = np.random.default_rng([seed, int(q * 100), 77])
            test = sample(10000, q, rng)
            a_star = float(np.clip(alpha_for_target(p_hat, q), 0, amax))
            base = {"seed": seed, "q": q, "a": a, "b": b, "p_hat": p_hat,
                    "acc_erm": acc_at(0.0, test), "acc_gb": acc_at(1.0, test),
                    "alpha_oracle": a_star, "acc_oracle": acc_at(a_star, test)}
            for m in MS:
                U = sample(m, q, rng)
                r = float((np.where(f.predict_proba(U.X) >= 0.5, 1, -1) == np.sign(U.X[:, 1])).mean())
                qh = q_from_agreement(r, a, b)
                ah = float(np.clip(alpha_for_target(p_hat, qh), 0, amax))
                rows.append({**base, "m": m, "r": r, "q_hat": qh, "alpha_hat": ah,
                             "acc_hat": acc_at(ah, test), "regret_theory": regret_sign(q, max(min(qh, 0.999), 0.001))})
        print("seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/e11_toy.csv", index=False)
    return df


# ------------------------------------------------------------------ real
def run_real(name):
    import waterbirds as wb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if name == "celeba":
        import celeba
        celeba.setup()
        sweep = pd.read_csv(ROOT / "results/e9_celeba.csv")
    else:
        sweep = pd.read_csv(ROOT / "results/e8_waterbirds.csv")
    X, y, agree, split = wb.load()
    g = wb.group_of(y, agree)
    place = np.where(agree == 1, y, 1 - y)             # the shortcut attribute itself
    tr_all, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    Xs = StandardScaler().fit(X[tr_all]).transform(X)
    # attribute classifier: predicts the shortcut from the image features (no test metadata used)
    att = LogisticRegression(C=0.01, max_iter=2000).fit(Xs[tr_all], place[tr_all])
    ahat = att.predict(Xs)
    att_acc = float((ahat[te] == place[te]).mean())
    rows = []
    for seed in wb.SEEDS:
        rng = np.random.default_rng(seed)
        tr = wb.balanced_train(y, agree, tr_all, rng)
        p_hat = agree[tr].mean()
        amax = 2 * p_hat / (2 * p_hat - 1) - 1e-3
        _, f = wb.fit(Xs[tr], y[tr], wb.alpha_weights(g[tr], 1.0), Xs[va], y[va], wb.world_weights(g[va], 0.5))
        hit = f.predict(Xs) == ahat
        a = class_avg_rate(hit[va], y[va], agree[va] == 1)
        b = class_avg_rate(hit[va], y[va], agree[va] == 0)
        curve = sweep[sweep.seed == seed]
        for q in QS:
            c = curve[curve.q == q].sort_values("alpha")
            acc_of = lambda al: float(np.interp(al, c.alpha.values, c.acc.values))
            a_star = float(np.clip((p_hat - q) / (p_hat - 0.5), 0, amax))
            base = {"seed": seed, "q": q, "a": a, "b": b, "att_acc": att_acc, "p_hat": p_hat,
                    "acc_erm": acc_of(0.0), "acc_gb": acc_of(1.0), "alpha_oracle": a_star,
                    "acc_oracle": acc_of(a_star), "acc_best_grid": float(c.acc.max())}
            # unlabeled test sample of size m in world q (class-balanced)
            te_g = [te[g[te] == k] for k in range(4)]
            probs = np.array([(1 - q) / 2, q / 2, (1 - q) / 2, q / 2])
            urng = np.random.default_rng([seed, int(q * 100), 11])
            for m in (100, 500, 2000):
                cnt = urng.multinomial(m, probs)
                U = np.concatenate([urng.choice(te_g[k], cnt[k], replace=True) for k in range(4)])
                r = float(hit[U].mean())
                qh = float(np.clip((r - b) / (a - b), 0, 1))
                ah = float(np.clip((p_hat - qh) / (p_hat - 0.5), 0, amax))
                rows.append({**base, "m": m, "r": r, "q_hat": qh, "alpha_hat": ah, "acc_hat": acc_of(ah)})
        print(name, "seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/e11_{name}.csv", index=False)
    return df


def summarize(df):
    s = df.groupby(["m", "q"]).agg(q_hat=("q_hat", "mean"), q_hat_sd=("q_hat", "std"),
                                   alpha_hat=("alpha_hat", "mean"), acc_hat=("acc_hat", "mean"),
                                   acc_oracle=("acc_oracle", "mean"), acc_gb=("acc_gb", "mean"),
                                   acc_erm=("acc_erm", "mean"), a=("a", "mean"), b=("b", "mean")).reset_index()
    s["loss_vs_oracle"] = s.acc_oracle - s.acc_hat
    return s


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--real")
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    if args.toy:
        d = run_toy(); s = summarize(d); s.to_csv(ROOT / "results/e11_toy_summary.csv", index=False)
    else:
        d = run_real(args.real); s = summarize(d); s.to_csv(ROOT / f"results/e11_{args.real}_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
