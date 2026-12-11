# InvDIV: Invariant Distributional Prediction. A generative approach under exogenous shifts

This repository contains

- the R package **invDIV** (folder `invDIV/`), which implements the method, and
- the code for all experiments and figures of the paper.

> A. Holovchak et al. *Invariant Distributional Prediction under Exogenous
> Shifts.* Submitted to the Journal of Machine Learning Research.
> **TODO: full author list and arXiv link.**

invDIV estimates the conditional distribution of an outcome `Y` given
predictors `X` in a form that stays valid when the distribution of
exogenous variables `Z` changes between the training and the test
environment. It fits three generative models with the energy score:

1. `g(Z, eps_X)` for the conditional distribution of `X` given `Z`;
2. a representation `h(X, Z)` of the part of `X` that is not explained by `Z`;
3. an outcome generator `f(X, h, eps_Y)` for the conditional distribution of `Y`
   given `X` and the representation. By default `f` is post-additive,
   `f(x, h, eps_Y) = f1(x) + f2(h, eps_Y)` (Assumption M1 of the paper).

The noise in `h` is annealed to zero during training, so the fitted `h` is a
deterministic function of `(X, Z)`. The predicted conditional means and
quantiles do not depend on the distribution of `Z` in the test environment.

## Installation

Requirements: R >= 4.3 and the R package `torch` with its backend.

```r
install.packages("torch")
torch::install_torch()
```

Install the package from the repository root:

```bash
R CMD INSTALL invDIV
```

## Minimal example

```r
library(invDIV)
set.seed(1)
n <- 1000
Z <- rnorm(n); U <- rnorm(n)          # Z exogenous, U hidden
X <- Z + U
Y <- tanh(X) + U + rnorm(n)

fit <- invdiv(Z = Z, X = X, Y = Y, epsx_dim = 10, epsh_dim = 10, epsy_dim = 10,
              alpha = 0.01, num_epochs = 500, silent = TRUE)
xg <- matrix(seq(-2, 2, length.out = 5))
predict(fit, Xtest = xg, type = "mean")
predict(fit, Xtest = xg, type = "quantile", quantiles = c(0.1, 0.5, 0.9))
```

This runs in about 20 seconds on a laptop CPU. Main arguments of `invdiv()`:
`alpha` (masking probability of the representation), `generator`
(`"post_additive"` or `"unrestricted"`), `h_noise_anneal` (fraction of
epochs after which the noise of `h` is zero; `NULL` for no annealing), and
encoder options for high-dimensional `Z` or `X`. See `?invdiv`.

Device: invDIV uses CUDA if available, else the Apple GPU (MPS), else the
CPU. Set `options(invDIV.device = "cpu")` to choose the device. On MPS the
results are not reproducible with a fixed seed; on CPU they are.

## Repository layout

```
invDIV/                 R package (the method)
baselines/              DIV (vendored DistributionIV variants), HSIC-X setup
experiments/
  common/setup.R        paths, quick mode, losses, run information
  S1_S3/                synthetic settings (S1)-(S3)
  S4/                   sigmoid benchmark (S4)
  vitaldb/              VitalDB PPG -> cardiac output, including IPP
figures/                one script per group of paper figures -> figures/out/
results/                stored results of the paper (small CSV files)
cluster/                example launchers for GPU machines
data/                   script that builds the VitalDB data (data/README.md)
renv.lock               R package versions
```

## Reproducing the figures

All commands are run from the repository root. Each figure script reads
the stored paper results in `results/` by default. With
`INVDIV_RESULTS=output/full` (or `output/quick`) it reads new runs instead.

| Paper figure | Run the experiment | Make the figure |
|---|---|---|
| (S1) `s1_mse`, `s1_pinball` | `bash experiments/S1_S3/run_all.sh` | `Rscript figures/fig_s1_s3.R` |
| (S2) `s2_mse_excess`, `s2_pinball_excess` | same | same |
| (S3) `mlpq10_mse`, `mlpq10_pinball` | same | same |
| (S4) `s4_mean`, `s4_quantile` | see `experiments/S4/README.md` | `Rscript figures/fig_s4.R` |
| VitalDB `cvar_nmse`, `cvar_npinball` | see `experiments/vitaldb/README.md` | `Rscript figures/fig_vitaldb.R` |
| Appendix (alpha): `s1_*_alpha_v2`, `s2_*_alpha_v2`, `mlpq10_*_alpha_v2` | part of `run_all.sh` | `Rscript figures/fig_s1_s3.R` |
| Appendix (alpha): `s4_mean_alpha`, `s4_quantile_alpha` | see `experiments/S4/README.md` | `Rscript figures/fig_s4.R` |
| `train_test` (covariate shift in (S1)–(S2)) | – | **not included: the script that made it was not found** |

The HSIC-X baselines are Python; see `baselines/hsicx/README.md`.

Checked: from the stored results, the figure scripts rebuild the plotted
data of the paper figures exactly ((S1)–(S3), (S4), VitalDB). Details are in
the README of each experiment folder.

### Quick mode

Every run script has a small-scale mode for checking that the code runs
(few runs, few epochs, small samples). It does not reproduce the paper
numbers.

```bash
INVDIV_QUICK=1 INVDIV_DEVICE=cpu bash experiments/S1_S3/run_all.sh
INVDIV_QUICK=1 INVDIV_DEVICE=cpu Rscript experiments/S4/run_s4.R
INVDIV_QUICK=1 INVDIV_DEVICE=cpu INVDIV_DATA=/path/to/vitaldb Rscript experiments/vitaldb/run_vitaldb.R
INVDIV_RESULTS=output/quick Rscript figures/fig_s1_s3.R
```

Measured on an Apple M4 Pro (CPU): (S1)–(S3) about 6 min (three settings in parallel),
(S4) 52 s, VitalDB 66 s (`run_vitaldb.R`, all three methods) plus 73 s for IPP.

### Full mode and runtimes

| Experiment | Paper setting | Runtime of the paper runs |
|---|---|---|
| (S1)–(S3) | 10 runs, 5000 epochs, n = 5000, alpha in {0.001, 0.01, 0.1} | 4.4–6.2 min per invDIV fit (Apple M4 Pro, MPS); about 2.5–3 h per setting for invDIV |
| (S4) | 40 runs, n in {1000, 5000, 10000}, 10000 epochs | about 20.5 h per alpha on one GPU (from file time stamps) |
| VitalDB | 10-fold subject-wise CV, alpha = 0.05 | invDIV: 68–81 min per fold on one GPU (from file time stamps); DIV, engression, IPP: not recorded |

Environment variables used by all scripts:

| variable | meaning | default |
|---|---|---|
| `INVDIV_QUICK` | `1` for quick mode | `0` |
| `INVDIV_DEVICE` | `cpu`, `cuda` or `mps` | automatic |
| `INVDIV_OUTPUT` | folder for new results | `output/quick` or `output/full` |
| `INVDIV_RESULTS` | results read by the figure scripts | `results` |
| `INVDIV_DATA` | folder with the VitalDB `.npy` files | `data/vitaldb` |

## Data

(S1)–(S4) are simulated; the scripts generate the data from fixed seeds.
`make_data.R` reproduces the stored paper data exactly.

The VitalDB data (Lee et al., 2022, *Scientific Data*) are openly
available at <https://vitaldb.net> under the terms of that site.
`data/make_vitaldb_data.py` downloads the cases and builds the three input
files; `data/README.md` describes the preprocessing and how the script was
checked against the paper files.

## Software environment

- R 4.5.2 (paper runs on the GPU cluster) and R 4.6.2 (local runs and the
  checks of this repository); `torch` 0.17.0. `renv.lock` records the
  versions of all R packages used here (from the local R 4.6.2 library):
  `renv::restore()`.
- GPU runs ((S4), VitalDB) used CUDA 12.8.
- HSIC-X: Python 3.14, see `baselines/hsicx/requirements.txt`.

## Seeds and reproducibility of random numbers

Seeds are fixed in every script and written to `run_info.txt` next to the
results. On CPU, a fit is reproducible: the package in `invDIV/` gives the
same losses and predictions as the code used for the paper (checked with
matched seeds). On GPUs, and in particular on the Apple GPU (MPS) used for
the (S1)–(S3) paper runs, training is not bit-reproducible with a fixed seed.
So a rerun gives new draws of the same estimators, not identical numbers.

## Licence

MIT, see `LICENSE`. The vendored DistributionIV variants keep their own MIT
licence. The HSIC-X code is not included.

## Use of AI tools

The methods, experiments and results are the authors' work. Claude
(Anthropic) was used only for the final version of this repository:
collecting the code from the project folders, cleaning and documenting it,
and checking that it reproduces the paper results.
