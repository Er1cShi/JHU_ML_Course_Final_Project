"""E12: reweighting with noisy or inferred group labels.

The dial w(alpha) is computed from noisy groups (Y, A_hat) instead of (Y, A).
Theory (theory.p_eff): if A_hat is independent of X given (Y, A), with
eta_c = P(A_hat != Y | A = Y) and eta_r = P(A_hat = Y | A != Y), the weighted data is the
environment with agreement p_eff(alpha) = p - alpha (p - m), m = p_eff(1) > 1/2, and no group
reweighting gets below pi_r = P(A = Y | A_hat != Y). The corrected dial solves p_eff = q.

Variants:
  eta in {0, 0.05, 0.1, 0.2}: A flipped at random (train and validation, independently).
  "inferred": no group labels; A_hat = Y on examples a cross-fitted ERM model gets right and
              -Y on the ones it gets wrong (the error-set idea of JTT, Liu et al. 2021). This
              noise depends on X, so the formula is only an approximation; we report the
              measured eta_c, eta_r and the realised p_eff.

    python src/noisy_groups.py --toy
    python src/noisy_groups.py --real waterbirds|celeba
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from theory import alpha_max_noisy, p_eff  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = 0.95
ETAS = (0.0, 0.05, 0.1, 0.2)


def rates(a_true_agree, a_hat_agree):
    eta_c = float((~a_hat_agree[a_true_agree]).mean())
    eta_r = float(a_hat_agree[~a_true_agree].mean())
    return eta_c, eta_r


# ------------------------------------------------------------------ toy
def run_toy():
    from data import SEEDS, Dataset, make_test_envs, make_train_val
    from metrics import evaluate
    from models import alpha_weights, fit_select
    from theory import acc_linear, linear_population_coef

    pop = {}

    def theory_acc(pe, q):
        k = round(pe, 3)
        if k not in pop:
            pop[k] = linear_population_coef(min(max(k, 0.001), 0.999), n_mc=400_000)
        return acc_linear(*pop[k], q)

    ENVQ = {"id": P, "no_corr": 0.5, "reversed": 0.1}
    rows = []
    for seed in SEEDS:
        pool, val, _ = make_train_val(P, seed)
        tr = pool.subset(8000)
        tests = make_test_envs(P, seed)
        variants = [(f"{e:g}", e) for e in ETAS] + [("inferred", None)]
        for name, eta in variants:
            rng = np.random.default_rng([seed, 999, int(100 * (eta or 0)) + (500 if eta is None else 0)])
            if eta is not None:
                an_tr = np.where(rng.random(len(tr)) < eta, -tr.a, tr.a)
                an_va = np.where(rng.random(len(val)) < eta, -val.a, val.a)
            else:
                # cross-fitted ERM: each half predicted by a model trained on the other half
                idx = rng.permutation(len(tr)); h = len(tr) // 2
                pred = np.empty(len(tr))
                for A_, B_ in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
                    m_, _ = fit_select("erm", Dataset(tr.X[A_], tr.y[A_], tr.a[A_]), val)
                    pred[B_] = np.where(m_.predict_proba(tr.X[B_]) >= 0.5, 1, -1)
                an_tr = np.where(pred == tr.y, tr.y, -tr.y)
                m_all, _ = fit_select("erm", tr, val)
                pv = np.where(m_all.predict_proba(val.X) >= 0.5, 1, -1)
                an_va = np.where(pv == val.y, val.y, -val.y)
            trn, van = Dataset(tr.X, tr.y, an_tr), Dataset(val.X, val.y, an_va)
            eta_c, eta_r = rates(tr.a == tr.y, an_tr == tr.y)
            amax = alpha_max_noisy(P, eta_c, eta_r)
            alphas = sorted(set(np.round(np.arange(0, amax, 0.25), 2)) | {1.89, round(amax - 0.02, 3)})
            for al in alphas:
                if al >= amax:
                    continue
                w = alpha_weights(trn, al)
                pe_hat = float(np.sum(w * (tr.a == tr.y)) / np.sum(w))
                pe_th = p_eff(P, al, eta_c, eta_r)
                model, _ = fit_select("erm", trn, van, alpha=al, weighted_val=True)
                for env, d in tests.items():
                    rows.append({"seed": seed, "variant": name, "eta_c": eta_c, "eta_r": eta_r, "alpha": al,
                                 "alpha_max": amax, "p_eff_hat": pe_hat, "p_eff_theory": pe_th, "q": ENVQ[env],
                                 "acc": evaluate(model, d)["acc"], "theory_acc": theory_acc(pe_th, ENVQ[env])})
        print("seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/e12_toy.csv", index=False)
    return df


# ------------------------------------------------------------------ real
def run_real(name, seeds=range(5)):
    import waterbirds as wb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if name == "celeba":
        import celeba
        celeba.setup()
    X, y, agree, split = wb.load()
    tr_all, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    Xs = StandardScaler().fit(X[tr_all]).transform(X)
    g_true = wb.group_of(y, agree)
    rows = []
    for seed in seeds:
        rng0 = np.random.default_rng(seed)
        tr = wb.balanced_train(y, agree, tr_all, rng0)
        p_hat = agree[tr].mean()
        for vname, eta in [(f"{e:g}", e) for e in ETAS if e > 0] + [("inferred", None)]:
            rng = np.random.default_rng([seed, 999, int(100 * (eta or 0)) + (500 if eta is None else 0)])
            ag = agree.copy()
            if eta is not None:
                flip = rng.random(len(ag)) < eta
                ag[tr] = np.where(flip[tr], 1 - agree[tr], agree[tr])
                ag[va] = np.where(flip[va], 1 - agree[va], agree[va])
            else:
                idx = rng.permutation(tr); h = len(idx) // 2
                for A_, B_ in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
                    clf = LogisticRegression(C=0.01, max_iter=2000).fit(Xs[A_], y[A_])
                    ag[B_] = (clf.predict(Xs[B_]) == y[B_]).astype(int)
                clf = LogisticRegression(C=0.01, max_iter=2000).fit(Xs[tr], y[tr])
                ag[va] = (clf.predict(Xs[va]) == y[va]).astype(int)
            gn = wb.group_of(y, ag)
            eta_c, eta_r = rates(agree[tr] == 1, ag[tr] == 1)
            pt = ag[tr].mean()
            amax = 2 * pt / (2 * pt - 1)
            alphas = [a for a in (0.0, 0.5, 1.0, 1.5, 1.89, 2.1, round(amax - 0.02, 3)) if a < amax]
            for al in sorted(set(alphas)):
                w = wb.alpha_weights(gn[tr], al)
                pe_hat = float(np.sum(w * agree[tr]) / np.sum(w))
                pa_noisy = pt - al * (pt - 0.5)       # what the practitioner believes
                C, clf = wb.fit(Xs[tr], y[tr], w, Xs[va], y[va], wb.world_weights(gn[va], pa_noisy))
                pred = clf.predict(Xs[te])
                for q in (0.95, 0.5, 0.1):
                    acc, _ = wb.acc_world(pred, y[te], g_true[te], q)
                    rows.append({"seed": seed, "variant": vname, "eta_c": eta_c, "eta_r": eta_r, "alpha": al,
                                 "alpha_max": amax, "p_eff_hat": pe_hat,
                                 "p_eff_theory": p_eff(p_hat, al, eta_c, eta_r), "q": q, "acc": acc})
            print(name, seed, vname, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/e12_{name}.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--real")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    df = run_toy() if args.toy else run_real(args.real)
    tag = "toy" if args.toy else args.real
    s = df.groupby(["variant", "alpha", "q"]).agg(
        eta_c=("eta_c", "mean"), eta_r=("eta_r", "mean"), p_eff_hat=("p_eff_hat", "mean"),
        p_eff_theory=("p_eff_theory", "mean"), acc=("acc", "mean"),
        **({"theory_acc": ("theory_acc", "mean")} if "theory_acc" in df else {})).reset_index()
    s.to_csv(ROOT / f"results/e12_{tag}_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
