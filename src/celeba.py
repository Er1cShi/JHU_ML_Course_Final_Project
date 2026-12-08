"""E9: the best-dial rule on a second real benchmark, CelebA (Liu et al. 2015; as used by Sagawa et al. 2020).

Label Y = blond hair, shortcut A = gender: in CelebA blond hair goes with being female.
"Agree" means the shortcut points to the label (blond & female, or not blond & male).
Same pipeline as E8 (src/waterbirds.py): frozen ImageNet ResNet-50 features, L2 logistic regression,
class-balanced training set with agreement p = 0.95, C chosen on alpha-weighted validation loss, and
test-world accuracy computed exactly from the four test-group accuracies. Group DRO as in E8b.

To keep CPU feature extraction short we extract a fixed random subset (seed 0):
  train pool: 8000 blond women, all 1387 blond men, 8000 non-blond men, 2000 non-blond women;
  val / test: every blond image plus 2000 non-blond men and 2000 non-blond women.
Each seed draws 4000 agreeing + 211 disagreeing images per class from the pool (p = 0.95).
Subsampling within groups does not bias the test-world accuracies, which use group accuracies only.

Usage:
  python src/celeba.py --extract PATH/TO/celebA_v1.0 --weights resnet50-0676ba61.pth  # data/celeba_resnet50.npz
  python src/celeba.py            # E9 dial sweep -> results/e9_*.csv
  python src/celeba.py --dro      # E9 Group DRO  -> results/e9_group_dro*.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import waterbirds as wb

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "celeba_resnet50.npz"
N_AGR, N_DIS = 4000, 211


def select(data_dir):
    a = pd.read_csv(Path(data_dir) / "list_attr_celeba.csv")
    s = pd.read_csv(Path(data_dir) / "list_eval_partition.csv")
    d = a.merge(s, on="image_id")
    d["y"] = (d.Blond_Hair == 1).astype(int)
    d["place"] = (d.Male == -1).astype(int)      # 1 = female; agree = (y == place), as in waterbirds.py
    rng = np.random.default_rng(0)
    keep = []
    def take(mask, k):
        idx = np.where(mask)[0]
        keep.extend(idx if k is None or k >= len(idx) else rng.choice(idx, k, replace=False))
    tr, va, te = (d.partition == i for i in (0, 1, 2))
    take(tr & (d.y == 1) & (d.place == 1), 8000); take(tr & (d.y == 1) & (d.place == 0), None)
    take(tr & (d.y == 0) & (d.place == 0), 8000); take(tr & (d.y == 0) & (d.place == 1), 2000)
    for m in (va, te):
        take(m & (d.y == 1), None)
        take(m & (d.y == 0) & (d.place == 0), 2000); take(m & (d.y == 0) & (d.place == 1), 2000)
    return d.iloc[np.sort(keep)].reset_index(drop=True)


def extract(data_dir, weights=None, batch=64):
    import torch
    import torchvision
    from PIL import Image
    meta = select(data_dir)
    if weights:
        net = torchvision.models.resnet50()
        net.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        net = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    net.fc = torch.nn.Identity(); net.eval()
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize(256), torchvision.transforms.CenterCrop(224),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(meta), batch):
            x = torch.stack([tf(Image.open(Path(data_dir) / "img_align_celeba" / f).convert("RGB"))
                             for f in meta.image_id.iloc[i:i + batch]])
            feats.append(net(x).numpy().astype(np.float32))
            if i % (batch * 20) == 0:
                print(f"{i}/{len(meta)}  {time.time() - t0:.0f}s", flush=True)
    FEAT.parent.mkdir(exist_ok=True)
    np.savez_compressed(FEAT, X=np.concatenate(feats), y=meta.y.values, place=meta.place.values,
                        split=meta.partition.values)


def load():
    z = np.load(FEAT)
    return z["X"].astype(np.float64), z["y"], (z["y"] == z["place"]).astype(int), z["split"]


def balanced_train(y, agree, idx, rng):
    out = []
    for c in (0, 1):
        for ag, k in ((1, N_AGR), (0, N_DIS)):
            pool = idx[(y[idx] == c) & (agree[idx] == ag)]
            out.append(rng.choice(pool, k, replace=False))
    return np.concatenate(out)


def setup():
    wb.FEAT = FEAT
    wb.load = load
    wb.balanced_train = balanced_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", metavar="DATA_DIR")
    ap.add_argument("--weights")
    ap.add_argument("--dro", action="store_true")
    args = ap.parse_args()
    if args.extract:
        extract(args.extract, args.weights); return
    setup()
    t0 = time.time()
    (ROOT / "results").mkdir(exist_ok=True)
    if args.dro:
        import waterbirds_dro as wd
        wd.load, wd.balanced_train = load, balanced_train
        df = wd.run()
        df.to_csv(ROOT / "results" / "e9_group_dro.csv", index=False)
        s = df.groupby("q").agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                worst_group=("worst_group", "mean")).reset_index()
        s.to_csv(ROOT / "results" / "e9_group_dro_summary.csv", index=False)
        print(s.round(3).to_string(index=False))
    else:
        df = wb.run()
        df.to_csv(ROOT / "results" / "e9_celeba.csv", index=False)
        s, best = wb.summarize(df)
        s.to_csv(ROOT / "results" / "e9_curves.csv", index=False)
        best.to_csv(ROOT / "results" / "e9_summary.csv", index=False)
        pd.set_option("display.width", 160)
        print(best.round(3).to_string(index=False))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
