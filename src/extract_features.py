"""Extract frozen image features for Waterbirds / CelebA with several backbones.

Backbones
  resnet50 : torchvision ImageNet ResNet-50 (IMAGENET1K_V1), penultimate layer, 2048-d (as in E8)
  clip     : OpenAI CLIP ViT-B/32 image encoder (HF transformers), pooled projection, 512-d
  dinov2   : DINOv2 ViT-S/14 (HF transformers), CLS token, 384-d

Output: data/<dataset>_<backbone>.npz with X, y, place, split (0 train / 1 val / 2 test), using
the official splits and every image (CelebA: all 202 599 images; Waterbirds: all 11 788).
place is the shortcut attribute (Waterbirds: water background; CelebA: female), so that
agree = (y == place) as in waterbirds.py / celeba.py.

    python src/extract_features.py waterbirds PATH/TO/waterbird_complete95_forest2water2 --backbone resnet50
    python src/extract_features.py celeba PATH/TO/celebA_v1.0 --backbone resnet50
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def meta_for(dataset, data_dir):
    data_dir = Path(data_dir)
    if dataset == "waterbirds":
        m = pd.read_csv(data_dir / "metadata.csv")
        return pd.DataFrame({"path": [str(data_dir / f) for f in m.img_filename], "y": m.y.values,
                             "place": m.place.values, "split": m.split.values})
    a = pd.read_csv(data_dir / "list_attr_celeba.csv")
    s = pd.read_csv(data_dir / "list_eval_partition.csv")
    d = a.merge(s, on="image_id")
    return pd.DataFrame({"path": [str(data_dir / "img_align_celeba" / f) for f in d.image_id],
                         "y": (d.Blond_Hair == 1).astype(int).values,
                         "place": (d.Male == -1).astype(int).values, "split": d.partition.values})


def build(backbone):
    import torch
    import torchvision.transforms as T
    if backbone == "resnet50":
        import torchvision
        net = torchvision.models.resnet50(weights="IMAGENET1K_V1")
        net.fc = torch.nn.Identity()
        tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        fwd = net
    elif backbone == "vit_swag":
        # torchvision ViT-B/16, weakly supervised SWAG pretraining (IG-3.6B hashtags) + ImageNet
        # linear head; CLS embedding, 768-d. Used as the non-ImageNet-supervised feature swap when
        # the CLIP / DINOv2 weights (Hugging Face CDN) cannot be downloaded.
        import torchvision
        net = torchvision.models.vit_b_16(weights="IMAGENET1K_SWAG_LINEAR_V1")
        net.heads = torch.nn.Identity()
        tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        fwd = net
    elif backbone == "clip":
        from transformers import CLIPVisionModelWithProjection
        net = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32")
        tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])])
        fwd = lambda x: net(pixel_values=x).image_embeds
    elif backbone == "dinov2":
        from transformers import AutoModel
        net = AutoModel.from_pretrained("facebook/dinov2-small")
        tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                        T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        fwd = lambda x: net(pixel_values=x).last_hidden_state[:, 0]
    else:
        raise ValueError(backbone)
    net.eval()
    return fwd, tf


class _DS:
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def extract(dataset, data_dir, backbone, batch=128, workers=3):
    import torch
    meta = meta_for(dataset, data_dir)
    fwd, tf = build(backbone)
    dl = torch.utils.data.DataLoader(_DS(list(meta.path), tf), batch_size=batch, num_workers=workers)
    feats, t0 = [], time.time()
    with torch.inference_mode():
        for i, x in enumerate(dl):
            feats.append(fwd(x).float().numpy())
            if i % 20 == 0:
                print(f"{i * batch}/{len(meta)}  {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "data" / f"{dataset}_{backbone}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, X=np.concatenate(feats).astype(np.float32), y=meta.y.values,
                        place=meta.place.values, split=meta.split.values)
    print("wrote", out, f"{time.time() - t0:.0f}s")


def extract_sharded(dataset, data_dir, backbone, batch=64, workers=3, shard=5120):
    """Resumable version for long CPU runs: images go in a fixed order (val, test, then train in
    random order, so an unfinished run leaves a random training subsample), one .npy per shard
    under data/shards/<dataset>_<backbone>/; the final npz is written once every shard exists."""
    import torch
    meta = meta_for(dataset, data_dir)
    sp = meta.split.values
    rng = np.random.default_rng(0)
    order = np.concatenate([np.where(sp == 1)[0], np.where(sp == 2)[0], rng.permutation(np.where(sp == 0)[0])])
    sdir = ROOT / "data" / "shards" / f"{dataset}_{backbone}"
    sdir.mkdir(parents=True, exist_ok=True)
    np.save(sdir / "order.npy", order)
    fwd, tf = build(backbone)
    n_sh = (len(order) + shard - 1) // shard
    t0 = time.time()
    for k in range(n_sh):
        f = sdir / f"{k:04d}.npy"
        if f.exists():
            continue
        idx = order[k * shard:(k + 1) * shard]
        dl = torch.utils.data.DataLoader(_DS(list(meta.path.values[idx]), tf), batch_size=batch,
                                         num_workers=workers)
        with torch.inference_mode():
            out = np.concatenate([fwd(x).float().numpy() for x in dl]).astype(np.float32)
        np.save(str(f) + ".tmp.npy", out)
        Path(str(f) + ".tmp.npy").rename(f)
        print(f"shard {k + 1}/{n_sh}  {time.time() - t0:.0f}s", flush=True)
    X = np.concatenate([np.load(sdir / f"{k:04d}.npy") for k in range(n_sh)])
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    out = ROOT / "data" / f"{dataset}_{backbone}.npz"
    np.savez_compressed(out, X=X[inv], y=meta.y.values, place=meta.place.values, split=sp)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["waterbirds", "celeba"])
    ap.add_argument("data_dir")
    ap.add_argument("--backbone", default="resnet50", choices=["resnet50", "vit_swag", "clip", "dinov2"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--sharded", action="store_true", help="resumable shard-by-shard extraction")
    a = ap.parse_args()
    (extract_sharded if a.sharded else extract)(a.dataset, a.data_dir, a.backbone, a.batch)
