"""E8: does the best-dial formula hold on real images? (Waterbirds, Sagawa et al. 2020)

Shortcut A = background (land / water), label Y = bird type (landbird / waterbird).
Features: ImageNet ResNet-50 penultimate layer (2048-d, frozen); classifier: L2 logistic regression.

Setup, mirroring the toy model:
  * Training set: the Waterbirds train split made class-balanced by subsampling landbirds,
    keeping the background agreement rate p = 0.95 inside each class (all 1113 waterbirds,
    1113 landbirds: 1057 on land, 56 on water). Resampled for each seed.
  * Dial: w(alpha) = (1 - alpha) + alpha * n / (4 n_g). The weights only move group mass, so the
    weighted training set has agreement p_alpha = p - alpha (p - 1/2) exactly (any data).
  * C is chosen by alpha-weighted log loss on the validation split, with group weights set so the
    validation set also has agreement p_alpha and balanced classes.
  * Test world q: class-balanced, background agrees with the label with probability q. Accuracy is
    computed exactly from the four test-group accuracies:
        Acc(q) = 1/2 sum_y [ q acc(y, agree) + (1 - q) acc(y, disagree) ].
  * Prediction (no fitting to these data): the best dial for world q is
        alpha*(q) = (p - q) / (p - 1/2).

Usage:
  python src/waterbirds.py --extract DATA_DIR   # writes data/waterbirds_resnet50.npz (needs torch)
  python src/waterbirds.py                     # results/e8_waterbirds.csv, e8_summary.csv
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "waterbirds_resnet50.npz"
P = 0.95
ALPHAS = tuple(np.round(np.arange(0.0, 2.1001, 0.1), 2))
QS = (0.95, 0.8, 0.5, 0.3, 0.1)
C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0)
SEEDS = tuple(range(10))


# ---------------------------------------------------------------- features
def extract(data_dir: str, weights: str | None = None, batch: int = 64):
    import torch
    import torchvision
    from PIL import Image

    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / "metadata.csv")
    net = torchvision.models.resnet50()
    if weights:
        net.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        net = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    net.fc = torch.nn.Identity()
    net.eval()
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize(256), torchvision.transforms.CenterCrop(224),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(meta), batch):
            x = torch.stack([tf(Image.open(data_dir / f).convert("RGB"))
                             for f in meta.img_filename.iloc[i:i + batch]])
            feats.append(net(x).numpy().astype(np.float32))
            if i % (batch * 20) == 0:
                print(f"{i}/{len(meta)}  {time.time() - t0:.0f}s", flush=True)
    FEAT.parent.mkdir(exist_ok=True)
    np.savez_compressed(FEAT, X=np.concatenate(feats), y=meta.y.values, place=meta.place.values,
                        split=meta.split.values)


# ---------------------------------------------------------------- experiment
def load():
    z = np.load(FEAT)
    agree = (z["y"] == z["place"]).astype(int)
    return z["X"].astype(np.float64), z["y"], agree, z["split"]


def group_of(y, agree):
    return 2 * y + agree          # 0: landbird disagree, 1: landbird agree, 2: waterbird disagree, 3: waterbird agree


def balanced_train(y, agree, idx, rng):
    """All waterbirds of the split; landbirds subsampled to the same count and agreement split."""
    wb = idx[y[idx] == 1]
    n_dis = int((agree[wb] == 0).sum())
    n_agr = len(wb) - n_dis
    lb = idx[y[idx] == 0]
    lb_agr = rng.choice(lb[agree[lb] == 1], n_agr, replace=False)
    lb_dis = rng.choice(lb[agree[lb] == 0], n_dis, replace=False)
    return np.concatenate([wb, lb_agr, lb_dis])


def alpha_weights(g, alpha):
    n = len(g)
    cnt = np.bincount(g, minlength=4).astype(float)
    return (1 - alpha) + alpha * n / (4 * cnt[g])


def world_weights(g, r):
    """Weights making a set class-balanced with agreement rate r (each class has mass 1/2)."""
    cnt = np.bincount(g, minlength=4).astype(float)
    target = np.array([(1 - r) / 2, r / 2, (1 - r) / 2, r / 2])
    return target[g] / cnt[g] * len(g)


def fit(Xtr, ytr, w, Xva, yva, wva):
    best = None
    for C in C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr, sample_weight=w)
        p = np.clip(clf.predict_proba(Xva)[:, 1].astype(np.float64), 1e-12, 1 - 1e-12)
        ll = -np.average(np.where(yva == 1, np.log(p), np.log(1 - p)), weights=wva)
        if best is None or ll < best[0]:
            best = (ll, C, clf)
    return best[1], best[2]


def acc_world(pred, y, g, q):
    a = np.array([(pred[g == k] == y[g == k]).mean() for k in range(4)])
    return 0.5 * (q * a[1] + (1 - q) * a[0]) + 0.5 * (q * a[3] + (1 - q) * a[2]), a


def run(pca: int = 0):
    X, y, agree, split = load()
    if pca:
        from sklearn.decomposition import PCA
        tr0 = np.where(split == 0)[0]
        X = PCA(pca, random_state=0).fit(X[tr0]).transform(X)
    g = group_of(y, agree)
    tr_all, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    sc = StandardScaler().fit(X[tr_all])
    Xs = sc.transform(X)
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tr = balanced_train(y, agree, tr_all, rng)
        p_hat = agree[tr].mean()
        for a in ALPHAS:
            w = alpha_weights(g[tr], a)
            pa = p_hat - a * (p_hat - 0.5)
            C, clf = fit(Xs[tr], y[tr], w, Xs[va], y[va], world_weights(g[va], pa))
            pred = clf.predict(Xs[te])
            for q in QS:
                acc, ga = acc_world(pred, y[te], g[te], q)
                rows.append({"seed": seed, "alpha": a, "p_hat": p_hat, "p_alpha": pa, "C": C, "q": q,
                             "acc": acc, "worst_group": ga.min(), "n_train": len(tr)})
        print(f"seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    s = df.groupby(["q", "alpha"]).acc.agg(["mean", "std"]).reset_index()
    out = []
    for q, t in s.groupby("q"):
        best = t.loc[t["mean"].idxmax()]
        pred = (P - q) / (P - 0.5)
        near = t.loc[(t.alpha - pred).abs().idxmin()]
        # per-seed argmax, to show the spread
        per_seed = df[df.q == q].groupby("seed").apply(lambda u: u.loc[u.acc.idxmax(), "alpha"])
        out.append({"q": q, "alpha_pred": pred, "alpha_best": best.alpha, "acc_best": best["mean"],
                    "acc_at_pred": near["mean"], "alpha_best_seed_mean": per_seed.mean(),
                    "alpha_best_seed_std": per_seed.std(),
                    "acc_alpha0": t.loc[t.alpha == 0, "mean"].item(),
                    "acc_alpha1": t.loc[t.alpha == 1, "mean"].item()})
    return s, pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", metavar="DATA_DIR")
    ap.add_argument("--weights", help="local resnet50 state dict (optional)")
    ap.add_argument("--pca", type=int, default=0, help="project features to this many PCA dims (0 = off)")
    args = ap.parse_args()
    if args.extract:
        extract(args.extract, args.weights)
        return
    t0 = time.time()
    df = run(args.pca)
    tag = f"_pca{args.pca}" if args.pca else ""
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / f"e8_waterbirds{tag}.csv", index=False)
    s, best = summarize(df)
    s.to_csv(ROOT / "results" / f"e8_curves{tag}.csv", index=False)
    best.to_csv(ROOT / "results" / f"e8_summary{tag}.csv", index=False)
    pd.set_option("display.width", 160)
    print(best.round(3).to_string(index=False))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
