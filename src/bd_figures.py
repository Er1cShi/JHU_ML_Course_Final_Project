"""Report figures for the held-out q-hat evaluation (E9) and the crossing ablation (E12).

    python src/bd_figures.py   -> figures/fig14_crossing.{pdf,png}, figures/fig15_fair_qhat.{pdf,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
INK, MUTED = "#0b0b0b", "#52514e"
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#b8434a"]
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
REAL = [("waterbirds_resnet50", "Waterbirds, ResNet-50"), ("waterbirds_vit_swag", "Waterbirds, ViT-B/16"),
        ("celeba_resnet50", "CelebA, ResNet-50")]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def crossing():
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7), gridspec_kw={"wspace": 0.38})
    s = pd.read_csv(RES / "d_toy_highdim_summary.csv")
    f = s[s.rule.str.startswith("C=")].copy()
    f["C"] = f.rule.str[2:].astype(float)
    for i, (d, t) in enumerate(f.groupby("d")):
        t = t.sort_values("C").dropna(subset=["crossing"])
        ax[0].plot(t.C, t.crossing, "o-", color=COL[i], ms=3.5, lw=1.5, label=f"d = {d}")
        ax[0].plot(t.C, t.alpha_peff_half, "x--", color=COL[i], ms=3.5, lw=1, alpha=0.8)
    for i, (k, name) in enumerate(REAL):
        t = pd.read_csv(RES / f"d_real_{k}_fixedC_summary.csv").sort_values("C")
        ax[1].plot(t.C, t.crossing, "o-", color=COL[i], ms=3.5, lw=1.5, label=name)
        ax[1].plot(t.C, t.alpha_peff_half, "x--", color=COL[i], ms=3.5, lw=1, alpha=0.8)
    for a, title in zip(ax[:2], ["(a) Gaussian model + d noise features", "(b) frozen image features"]):
        a.set_xscale("log"); a.axhline(1, color=MUTED, lw=0.8, ls=":")
        a.set_xlabel("C (fixed; larger = weaker L2)"); a.set_ylim(0.7, 2.15); a.set_title(title)
        a.legend(frameon=False, fontsize=7, loc="lower center", ncol=2 if a is ax[0] else 1,
                 bbox_to_anchor=(0.5, -0.47 if a is ax[0] else -0.55))
    ax[0].set_ylabel("alpha where test worlds tie")
    for i, (k, _) in enumerate(REAL):
        t = pd.read_csv(RES / f"d_real_{k}_fixedC_summary.csv")
        ax[2].scatter(t.alpha_peff_half, t.crossing, s=14, color=COL[i], marker="x", lw=1)
        ax[2].scatter(t.crossing_val, t.crossing, s=14, facecolor="none", edgecolor=COL[i], lw=1)
    t = f[f.d > 0].dropna(subset=["crossing"])
    ax[2].scatter(t.alpha_peff_half, t.crossing, s=12, color="#9a9994", marker="x", lw=1)
    ax[2].plot([0.7, 2.15], [0.7, 2.15], color=MUTED, ls=":", lw=0.8)
    ax[2].scatter([], [], color="#9a9994", marker="x", s=14, label="p_res = 1/2, Gaussian")
    ax[2].scatter([], [], color=INK, marker="x", s=14, label="p_res = 1/2, images")
    ax[2].scatter([], [], facecolor="none", edgecolor=INK, s=14, label="validation crossing, images")
    ax[2].set_xlim(0.7, 2.15); ax[2].set_ylim(0.7, 2.15)
    ax[2].set_xlabel("predicted alpha"); ax[2].set_ylabel("test crossing"); ax[2].set_title("(c) predicting the crossing")
    ax[2].legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.55))
    fig.text(0.5, 1.0, "solid: measured crossing; dashed: alpha where p_res = 1/2 (training data only); mean of 5 seeds",
             ha="center", color=MUTED, fontsize=7)
    save(fig, "fig14_crossing")


def fair_qhat():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    shades = ["#9cc3ef", "#4f8fdc", "#16457f"]
    for j, (k, name) in enumerate([("waterbirds", "Waterbirds"), ("celeba", "CelebA")]):
        t = pd.read_csv(RES / f"b_fair_qhat_{k}_resnet50_summary.csv")
        for i, m in enumerate([100, 500, 2000]):
            u = t[t.m == m]
            ax[j].errorbar(u.q + (i - 1) * 0.012, u.hat_minus_gb,
                           yerr=[u.hat_minus_gb - u.hat_minus_gb_lo, u.hat_minus_gb_hi - u.hat_minus_gb],
                           fmt="o", ms=3.5, capsize=2, lw=1, color=shades[i], label=f"alpha(q-hat) - GB, m = {m}")
        u = t[t.m == 500]
        ax[j].errorbar(u.q + 0.03, u.oracle_minus_hat,
                       yerr=[u.oracle_minus_hat - u.oracle_minus_hat_lo, u.oracle_minus_hat_hi - u.oracle_minus_hat],
                       fmt="s", ms=3.5, capsize=2, lw=1, color="#eb6834", label="alpha*(q) - alpha(q-hat), m = 500")
        ax[j].axhline(0, color=MUTED, lw=0.8); ax[j].set_title(name); ax[j].set_xlabel("test world q = P(A = Y)")
    ax[0].set_ylabel("accuracy difference")
    ax[0].legend(frameon=False, fontsize=7, loc="lower center", ncol=4, bbox_to_anchor=(1.05, 1.1))
    save(fig, "fig15_fair_qhat")


if __name__ == "__main__":
    crossing()
    fair_qhat()
