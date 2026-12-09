"""E11: K-class extension of the reweighting dial.

Setting. Y ~ Uniform{0..K-1}; shortcut attribute A = Y w.p. p, otherwise uniform over the
other K-1 classes. Groups are the K^2 cells (Y, A). The dial weights are
    w(alpha) = (1 - alpha) + alpha * n / (K^2 n_g).
The K agreeing cells carry mass p, so after reweighting
    p_alpha = (1 - alpha) p + alpha / K = p - alpha (p - 1/K),
weights stay >= 0 for alpha <= alpha_max = K p / (K p - 1), and the dial that matches a
test world with P(A = Y) = q is
    alpha* = (p - q) / (p - 1/K).
K = 2 recovers the binary formulas. alpha_max -> 1 as K grows, so the room for
"over-balancing" shrinks with the number of classes.

Toy:   Xs = MU * e_Y + N(0, I_K)   (stable),   Xz = e_A + 0.2 N(0, I_K)   (shortcut).
       Multinomial logistic regression on [Xs, Xz] (2K features).
       Theory = the same model fit on a very large sample of the world p_alpha.
MNIST: 10 digits; observed label Y = digit w.p. Q, else a uniformly random other class
       (so the digit is a cue of accuracy Q); A drawn as a 4x4 bright square at one of
       10 border positions. Bayes theory: the model follows the square iff p_alpha > Q,
       so accuracy = q when p_alpha > Q and Q when p_alpha < Q (switch at
       alpha = (p - Q) / (p - 1/K)).

Usage:
    python src/multiclass.py --toy
    python src/multiclass.py --mnist [--quick]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

P = 0.95
MU = 1.5
SIGMA_Z = 0.2
Q_TEST = (0.95, 0.5, 0.1, 0.0)


# ----------------------------------------------------------------------------- theory
def p_alpha_k(p, alpha, K):
    return p - alpha * (p - 1.0 / K)


def alpha_max_k(p, K):
    return K * p / (K * p - 1.0)


def alpha_star_k(p, q, K):
    return (p - q) / (p - 1.0 / K)


def weights_k(y, a, alpha, K):
    g = y * K + a
    counts = np.bincount(g, minlength=K * K).astype(float)
    return (1 - alpha) + alpha * len(y) / (K * K * counts[g])


# ----------------------------------------------------------------------------- toy
def sample_toy(n, p, K, rng):
    y = rng.integers(0, K, n)
    agree = rng.random(n) < p
    off = (y + rng.integers(1, K, n)) % K  # uniform over the other K-1 classes
    a = np.where(agree, y, off)
    xs = MU * np.eye(K)[y] + rng.standard_normal((n, K))
    xz = np.eye(K)[a] + SIGMA_Z * rng.standard_normal((n, K))
    return np.hstack([xs, xz]), y, a


def fit(X, y, w=None, C=1.0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=2000, tol=1e-6).fit(X, y, sample_weight=w)


def run_toy(Ks=(2, 3, 5, 10), n=20000, seeds=range(5), n_pop=200_000, n_alpha=12):
    rows, theory, t0 = [], [], time.time()
    for K in Ks:
        amax = alpha_max_k(P, K)
        grid = sorted(set(np.round(np.linspace(0, amax - 0.01, n_alpha), 3).tolist()
                          + [round(min(alpha_star_k(P, q, K), amax - 0.01), 3) for q in Q_TEST if q < P]))
        tests = {q: sample_toy(50_000, q, K, np.random.default_rng([K, 99, round(q * 100)])) for q in Q_TEST}
        for alpha in grid:
            pa = p_alpha_k(P, alpha, K)
            Xp, yp, _ = sample_toy(n_pop, max(pa, 0.0), K, np.random.default_rng([K, 7, round(alpha * 1000)]))
            mp = fit(Xp, yp, C=1e4)
            for q, (Xt, yt, _) in tests.items():
                theory.append({"K": K, "alpha": alpha, "p_alpha": pa, "q": q,
                               "theory_acc": float((mp.predict(Xt) == yt).mean())})
            for s in seeds:
                rng = np.random.default_rng([K, s, 1])
                X, y, a = sample_toy(n, P, K, rng)
                Xv, yv, av = sample_toy(n // 4, P, K, np.random.default_rng([K, s, 2]))
                w = weights_k(y, a, alpha, K)
                pa_meas = float((w * (y == a)).sum() / w.sum())
                best = None
                for C in (0.01, 0.1, 1.0):
                    m = fit(X, y, w, C)
                    wv = weights_k(yv, av, alpha, K)
                    pr = np.clip(m.predict_proba(Xv)[np.arange(len(yv)), yv], 1e-12, 1)
                    ll = -(wv * np.log(pr)).sum() / wv.sum()
                    if best is None or ll < best[0]:
                        best = (ll, m, C)
                for q, (Xt, yt, _) in tests.items():
                    rows.append({"K": K, "seed": s, "alpha": alpha, "p_alpha": pa, "p_alpha_meas": pa_meas,
                                 "q": q, "C": best[2], "acc": float((best[1].predict(Xt) == yt).mean())})
            print(f"K={K} alpha={alpha:.3f} done {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).merge(pd.DataFrame(theory), on=["K", "alpha", "p_alpha", "q"])
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / "e13_multiclass_toy.csv", index=False)
    summarize_toy(df)


def summarize_toy(df):
    m = df.groupby(["K", "q", "alpha"]).agg(acc=("acc", "mean"), theory=("theory_acc", "first"),
                                             pa=("p_alpha", "first"), pa_meas=("p_alpha_meas", "mean")).reset_index()
    out = []
    for (K, q), g in m.groupby(["K", "q"]):
        if q >= P:
            continue
        a_star = min(alpha_star_k(P, q, K), alpha_max_k(P, K) - 0.01)
        i = (g.alpha - a_star).abs().idxmin()
        out.append({"K": K, "q": q, "alpha_max": alpha_max_k(P, K), "alpha_star": a_star,
                    "best_alpha": g.loc[g.acc.idxmax(), "alpha"], "best_acc": g.acc.max(),
                    "acc_at_star": g.loc[i, "acc"], "acc_alpha1": g.loc[(g.alpha - 1).abs().idxmin(), "acc"],
                    "acc_alpha0": g.loc[g.alpha.idxmin(), "acc"],
                    "mean_abs_gap_theory": (g.acc - g.theory).abs().mean(),
                    "max_abs_pa_gap": (g.pa - g.pa_meas).abs().max()})
    s = pd.DataFrame(out)
    s.to_csv(RES / "e13_multiclass_toy_summary.csv", index=False)
    print(s.round(4).to_string())


# ----------------------------------------------------------------------------- MNIST
Q_DIGIT = 0.75
POS = [(0, 0), (0, 8), (0, 16), (0, 24), (8, 24), (16, 24), (24, 24), (24, 12), (24, 0), (12, 0)]


def make_env10(x, digit, p, rng, K=10):
    n = len(digit)
    y = np.where(rng.random(n) < Q_DIGIT, digit, (digit + rng.integers(1, K, n)) % K)
    a = np.where(rng.random(n) < p, y, (y + rng.integers(1, K, n)) % K)
    img = x.copy()
    for k, (r, c) in enumerate(POS):
        img[a == k, r:r + 4, c:c + 4] = 1.0
    return img, y, a


def mnist_theory(pa, q):
    return q if pa > Q_DIGIT else Q_DIGIT


def run_mnist(quick=False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from mnist_shortcut import _download, _read

    class CNN10(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(1, 16, 3, padding=1)
            self.c2 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc1 = nn.Linear(32 * 7 * 7, 64)
            self.fc2 = nn.Linear(64, 10)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.c1(x)), 2)
            x = F.max_pool2d(F.relu(self.c2(x)), 2)
            return self.fc2(F.relu(self.fc1(x.flatten(1))))

    def T(x):
        return torch.from_numpy(np.ascontiguousarray(x))

    @torch.no_grad()
    def logits(model, x):
        model.eval()
        return torch.cat([model(T(x[i:i + 4096]).unsqueeze(1)) for i in range(0, len(x), 4096)])

    def wce(lg, y, w):
        return (w * F.cross_entropy(lg, y, reduction="none")).sum() / w.sum()

    _download()
    xtr_all, dtr_all = _read("train_x"), _read("train_y")
    xte, dte = _read("test_x"), _read("test_y")
    K = 10
    amax = alpha_max_k(P, K)
    alphas = [0.0, 1.0] if quick else [0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 1.0, round(amax - 0.01, 3)]
    seeds = [0] if quick else [0, 1, 2]
    epochs = 1 if quick else 8
    rows, t0 = [], time.time()
    for seed in seeds:
        rng = np.random.default_rng([seed, 11])
        perm = rng.permutation(len(dtr_all))
        nv = len(perm) // 10
        xtr, ytr, atr = make_env10(xtr_all[perm[nv:]], dtr_all[perm[nv:]], P, rng)
        xva, yva, ava = make_env10(xtr_all[perm[:nv]], dtr_all[perm[:nv]], P, rng)
        tests = {q: make_env10(xte, dte, q, np.random.default_rng([seed, 12, round(q * 100)])) for q in Q_TEST}
        for alpha in alphas:
            torch.manual_seed(seed)
            model = CNN10()
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            wtr = T(weights_k(ytr, atr, alpha, K).astype(np.float32))
            wva = T(weights_k(yva, ava, alpha, K).astype(np.float32))
            xt, yt, yv = T(xtr).unsqueeze(1), T(ytr), T(yva)
            gen = torch.Generator().manual_seed(seed)
            best, state = np.inf, None
            for _ in range(epochs):
                model.train()
                pm = torch.randperm(len(yt), generator=gen)
                for i in range(0, len(pm), 128):
                    b = pm[i:i + 128]
                    loss = wce(model(xt[b]), yt[b], wtr[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                vl = wce(logits(model, xva), yv, wva).item()
                if vl < best:
                    best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
            w = weights_k(ytr, atr, alpha, K)
            pa = p_alpha_k(P, alpha, K)
            for q, (x, y, a) in tests.items():
                pred = logits(model, x).argmax(1).numpy()
                rows.append({"seed": seed, "alpha": alpha, "p_alpha": pa,
                             "p_alpha_meas": float((w * (ytr == atr)).sum() / w.sum()), "q": q,
                             "acc": float((pred == y).mean()), "follows_square": float((pred == a).mean()),
                             "theory_acc": mnist_theory(pa, q)})
            print(f"seed {seed} alpha {alpha} done {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = RES / ("e13_multiclass_mnist_quick.csv" if quick else "e13_multiclass_mnist.csv")
    df.to_csv(out, index=False)
    s = df.groupby(["alpha", "q"]).agg(acc=("acc", "mean"), sd=("acc", "std"), theory=("theory_acc", "first"),
                                       sq=("follows_square", "mean"))
    print(s.unstack("q").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--mnist", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.toy:
        run_toy()
    if args.mnist:
        run_mnist(args.quick)
