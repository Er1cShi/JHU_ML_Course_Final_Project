# Shortcut Learning under Spurious Correlation Shifts

JHU Machine Learning course final project (Fall 2026).

A model trained where a "shortcut" feature is highly correlated with the label can score well
in distribution and fail when that correlation changes. We study this in a synthetic setting
where the optimal predictor is known in closed form, so every experiment can be checked
against a theoretical prediction made before it is run. We then test the predictions on images
(MNIST with a CNN) and on two real-photo benchmarks (Waterbirds, CelebA), and extend the theory to
an unknown test world, noisy group labels and more than two classes.

- Report (NeurIPS style, main text 8 pages): [report/main.pdf](report/main.pdf)
- Results brief in Chinese (data, methods, figures, results): [docs/Project_Results_Brief.pdf](docs/Project_Results_Brief.pdf)

## Setting

- Label `Y` uniform on {-1, +1}
- Stable feature `Xs = Y + N(0, 1)` (same in every environment)
- Shortcut attribute `A = Y` with probability `p`, else `-Y`; shortcut feature `Xz = A + 0.2 N(0, 1)`
- Train with `p` in {0.60, 0.80, 0.95}, `n` in {500, 2000, 8000}; test at `p_test` = `p` (ID), 0.5, 0.1

Methods: ERM (L2 logistic regression), group-balanced reweighting `n / (4 n_g)` over the four
(Y, A) groups, a stable-feature-only reference, and the interpolation
`w(alpha) = (1 - alpha) + alpha * n / (4 n_g)`. With K classes the groups are the K^2 cells (Y, A)
and the weights are `(1 - alpha) + alpha * n / (K^2 n_g)`.

The key identity: weighting by `w(alpha)` turns the training data into a world with
`p_alpha = p - alpha (p - 1/K)`, so the best dial for a test world with `P(A = Y) = q` is
`alpha* = (p - q) / (p - 1/K)` (K = 2 for binary), valid up to `alpha_max = K p / (K p - 1)`.

## Main results

| | Finding |
|---|---|
| E1/E2 | ERM accuracy matches the large-sample theory (mean abs. error 0.0018 over 81 settings). More data does not fix OOD accuracy: at `p = 0.95`, reversed-env accuracy stays at about 0.39 for every `n`. |
| E1 | Group balancing gives about `Phi(1) = 0.841` in every environment, at an ID cost of about 0.117 when `p = 0.95`. |
| E3 | Reweighting by `w(alpha)` turns the training distribution into the environment `p_alpha = p - alpha (p - 1/2)`, so the whole ID/OOD trade-off is closed form; `alpha* = (p - p_test) / (p - 1/2)` is optimal for a known test environment (can exceed 1). C must be selected with the same alpha-weighted validation loss. |
| E4 | On MNIST 0 vs 1 with a corner marker and 25% label noise, a CNN switches from the marker to the digit near the predicted `p_alpha = 0.75` and to the inverted marker near `p_alpha = 0.25`. |
| E1b | Adding m shortcut-free examples to n training examples equals the dial at `alpha = m/(n+m)` (matches theory within 0.003). |
| E5 | With a second, unlabeled shortcut, balancing the known one removes its counterweight: accuracy when the hidden shortcut flips falls from 0.92 to 0.67 at `alpha = 1`. |
| E6 | If q is only known to lie in an interval, the minimax dial moves the training world to the point of the interval closest to 1/2; measured best alpha = predicted 1.22 / 1.00 / 0.56. |
| E7 | Group DRO lands on the group-balanced point, as predicted. |
| E8 | Real photos (frozen ResNet-50 features + logistic regression): `alpha*` is within 0.005 of the best dial on Waterbirds and CelebA. Reversed world (q = 0.1): Waterbirds ERM 0.696, balanced 0.871, Group DRO 0.878, `alpha*` 0.917; CelebA 0.648 / 0.817 / 0.833 / 0.890. |
| E9 | q can be estimated from unlabeled test data (BBSE-style); the dial from the estimate loses at most 0.006 (toy), 0.0003 (Waterbirds), 0.001 (CelebA) against the dial from the true q. |
| E10 | Noisy group labels shrink the reachable worlds in closed form; at `alpha = 1.89` reversed-world accuracy on Waterbirds falls from 0.917 to 0.871 / 0.832 / 0.767 at 5 / 10 / 20% noise. Groups inferred from ERM errors: the formula predicts the group mix but not the accuracy. |
| E12 (App. C) | Held-out check of E9 on real images: q is estimated on one group-stratified half of the test set and accuracy is measured on the other. For m >= 500 the loss against the true-q dial is at most 0.001 (Waterbirds) and 0.004 (CelebA); gain over alpha = 1 at q = 0.1 is 0.055 / 0.064. |
| E13 (App. D) | Why the measured crossing on real features sits above alpha = 1: varying C, training size and backbone (ResNet-50, ViT-B/16 SWAG), the crossing rises from 1.3-1.6 to 2.0-2.1 as minority training images become fitted; noise features reproduce it in the Gaussian model; a group-labeled validation set locates it within 0.07. |
| E11 | K classes (toy K = 2/3/5/10, 10-class MNIST): `alpha*` within 0.0012 of the best in the toy; the gain from over-balancing shrinks with K (0.142 / 0.073 / 0.024 / 0.007 at q = 0) while under-balancing matters more. The 10-class CNN switches from the square to the digit gradually (halfway at alpha about 0.28 vs predicted 0.235). |

Figures are in `figures/` (PDF for the report, PNG previews).

## Repository layout

```
src/
  data.py             synthetic data generator (nested training sets, fixed seeds)
  theory.py           closed-form / numerical predictions (Bayes, linear optimum, p_alpha)
  check_data.py       sanity checks: generator vs theory by Monte Carlo
  models.py           ERM / group balanced / stable only / alpha weights, C selection
  metrics.py          accuracy, worst-group accuracy, log loss
  run_experiments.py  E1/E2 (default) and E3 (--e3)
  mnist_shortcut.py   E4 (MNIST, needs torch; downloads MNIST to data/mnist)
  multi_shortcut.py   E5 (two shortcuts, only one reweighted)
  robust_alpha.py     E6 (minimax alpha for an interval of test correlations)
  group_dro.py        E7 (Group DRO baseline)
  waterbirds.py       E8 (Waterbirds real photos: best-dial rule with frozen ResNet-50 features)
  waterbirds_dro.py   E8b (Group DRO on the same Waterbirds features, for comparison)
  celeba.py           E8 on CelebA (blond hair vs. gender; dial sweep and Group DRO)
  extra_data.py       E1b: adding shortcut-free data = the dial at alpha = m/(n+m)
  estimate_q.py       E9: estimate the test correlation q from unlabeled test data, then set the dial
  noisy_groups.py     E10: dial with noisy group labels (Prop. 4) and with groups inferred from ERM errors
  multiclass.py       E11: K-class dial (p_alpha = p - alpha(p - 1/K)); toy K=2/3/5/10 and 10-class MNIST CNN
  feats.py            shared helpers for E12/E13 (load frozen features, E8 protocol, C grid)
  extract_features.py frozen features for Waterbirds / CelebA (ResNet-50, ViT-B/16 SWAG, ...) -> data/<dataset>_<backbone>.npz
  b_fair_qhat.py      E12: held-out q estimation (estimate on one half of the test set, evaluate on the other)
  d_toy_highdim.py    E13 toy: Gaussian model plus d noise features; crossing vs residual-weighted agreement
  d_real_ablation.py  E13 real: crossing vs C, training size and backbone on Waterbirds / CelebA
  bd_figures.py       figures for E12/E13 (fig14_crossing, fig15_fair_qhat)
  analysis.py         summary tables, paired bootstrap CIs, all figures
  make_illustrations.py  data scatter, MNIST examples and pipeline illustrations (fig0_*)
results/              CSV outputs of every experiment (results.csv, e3_*, ... e13_*, b_fair_qhat_*, d_*; *_summary.csv)
figures/              fig0-fig15 (PDF for the report, PNG previews)
report/               main.tex, references.bib, NeurIPS style file, compiled main.pdf
docs/                 Project_Results_Brief.pdf (Chinese results brief)
slides/               presentation .pptx, speech script, Mock_QA.pdf, reweighting-dial.html demo
data/                 downloaded datasets and extracted features (not in git)
```

## Running (macOS / Linux / Windows)

Python 3.10 or newer.

```bash
git clone https://github.com/Er1cShi/JHU_ML_Course_Final_Project.git
cd JHU_ML_Course_Final_Project
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/check_data.py           # sanity checks (seconds)
python src/run_experiments.py      # E1/E2 -> results/results.csv (~20 s)
python src/run_experiments.py --e3 # E3 -> results/e3_alpha.csv (~1-2 min)
python src/mnist_shortcut.py       # E4 -> results/e4_mnist.csv (~4 min on CPU)
python src/multi_shortcut.py       # E5 -> results/e5_multi.csv (~20 s)
python src/robust_alpha.py         # E6 -> results/e6_robust.csv (~20 s)
python src/group_dro.py            # E7 -> results/e7_group_dro.csv (~4 min)
# E8 needs torch/torchvision, the Waterbirds tarball (WILDS/CodaLab, waterbird_complete95_forest2water2)
# and ResNet-50 ImageNet weights:
python src/waterbirds.py --extract PATH/TO/waterbirds --weights resnet50-0676ba61.pth   # ~10 min -> data/
python src/waterbirds.py            # E8 -> results/e8_*.csv (~11 min); add --pca K for K-dim features
python src/waterbirds_dro.py        # E8b Group DRO -> results/e8_group_dro*.csv (~4 min)
python src/celeba.py --extract PATH/TO/celebA_v1.0 --weights resnet50-0676ba61.pth  # ~30 min -> data/ (WILDS CelebA)
python src/celeba.py                # CelebA dial sweep -> results/e9_*.csv (~40 min)
python src/celeba.py --dro          # CelebA Group DRO -> results/e9_group_dro*.csv (~10 min)
python src/extra_data.py            # E1b -> results/e10_*.csv (~1 min)
python src/estimate_q.py --toy      # E9 toy -> results/e11_toy*.csv (~2 min)
python src/estimate_q.py --real waterbirds   # E9 real (also: celeba) -> results/e11_<name>*.csv
python src/noisy_groups.py --toy    # E10 toy -> results/e12_toy*.csv (~3 min)
python src/noisy_groups.py --real waterbirds # E10 real (also: celeba) -> results/e12_<name>*.csv (30-60 min)
python src/multiclass.py --toy       # E11 toy -> results/e13_multiclass_toy*.csv (~9 min)
python src/multiclass.py --mnist     # E11 10-class MNIST CNN -> results/e13_multiclass_mnist.csv (~25 min CPU)
python src/extract_features.py waterbirds PATH/TO/waterbirds --backbone resnet50   # also: celeba, --backbone vit_swag
python src/b_fair_qhat.py waterbirds   # E12 (also: celeba) -> results/b_fair_qhat_*.csv
python src/d_toy_highdim.py            # E13 toy -> results/d_toy_*.csv
python src/d_real_ablation.py waterbirds --backbone resnet50   # E13 real (also: celeba; --backbone vit_swag; --cv 5)
python src/bd_figures.py               # fig14_crossing, fig15_fair_qhat
python src/analysis.py             # tables + figures/ (~40 s)
```

All runs use fixed seeds, so the CSVs and figures are reproduced exactly up to library
differences. Run every command from the repository root.
