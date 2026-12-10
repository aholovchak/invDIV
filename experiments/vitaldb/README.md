# VitalDB: cardiac output from PPG (real-data experiment)

Prediction of cardiac output (CO, Y) from 10 s PPG segments (X) with 10-fold
subject-wise cross-validation. Each subject is one environment; Z is the
one-hot subject indicator. Held-out subjects are never used for fitting, so the
test distribution of (X, Y) is that of new subjects. The figures show, for each
method, the mean of the subject-level losses above their q-quantile (CVaR).

The data are not in the repository; `data/make_vitaldb_data.py` builds them
(see `data/README.md`).

## Files

| File | Role |
|---|---|
| `run_vitaldb.R` | invDIV, DIV and engression (method set via `METHODS`) |
| `ipp/ipp_common.R`, `ipp/stage1_cnn_features.R`, `ipp/stage2_ipp_fold.R` | IPP baseline |
| `invDIVcnn/` | frozen invDIV package variant used for this experiment (package name `invDIV`) |
| `pa_inject.R` | replaces the outcome generator by the post-additive form f(x, v, e) = f1(x) + f2(v, e) |
| `anneal_inject.R` | anneals the noise of h: scale 1 at epoch 1, linearly to 0 at half the epochs, 0 afterwards |
| `make_synthetic_data.R` | synthetic stand-in files (not VitalDB) for smoke tests |
| `../../figures/fig_vitaldb.R` | `cvar_nmse.pdf`, `cvar_npinball.pdf` |
| `../../cluster/run_vitaldb.sh` | example launcher for the full run |
| `../../results/vitaldb/` | stored subject-level metrics of the paper runs |

## Pipeline (per fold)

1. Centre X and Y per subject (one scalar mean per subject each).
2. Fit a 1D-CNN least-squares regression of Y on raw PPG on the training
   subjects (100 epochs, Adam, lr 3e-4). Its 64-dimensional penultimate layer
   U = E(X) is the covariate of all methods.
3. Fit on (U, Z, Y):
   - **invDIV**: alpha = 0.05, epsh_dim = 10, h_dim = 32, 3 layers, width 64,
     post-additive outcome generator, annealed noise of h;
   - **DIV**: `baselines/DistributionIV_CNN`, 3 layers;
   - **engression**: invDIVcnn with `engression = TRUE`, original generator, 3 layers;
   - **IPP**: same network as engression, loss mean_e R_e + lambda Var_e(R_e)
     with R_e the energy score of subject e; lambda chosen from
     {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100} by an inner
     split of the training subjects (25 % validation subjects, criterion: mean
     of the worst 50 % validation subjects' normalised CRPS), then refitted.
   All: 10000 epochs x 5 batches of 256 (50,000 Adam steps, lr 1e-3).
4. Estimate the mean and the 0.1, 0.5, 0.9 quantiles of the conditional
   distribution of Y given U for the test subjects from 100 samples.
5. Smooth Y and the predictions per subject (causal EMA, window 16). Per test
   subject: MSE, nMSE = MSE / Var(Y), pinball losses / sd(Y).

## Seeds

- Folds: `set.seed(2026)`, random order of the sorted subject ids, folds assigned cyclically.
- CNN of fold k: `1 + 50000 k`.
- Method in fold k: `1 + 10000 k + i`, i = 1 (DIV), 2 (engression), 3 (invDIV), 4 (IPP).
- IPP: inner split `1 + 10000 k + 4 + 7`; lambda at grid position j: `1 + 10000 k + 4 + 100 j`.

Results are not bit-identical across devices (CUDA, MPS, CPU).

## Commands

From the repository root:

```sh
# quick check (first 12 subjects, 3 folds, 2 CNN epochs, 20 epochs, CPU)
INVDIV_QUICK=1 INVDIV_DATA=<folder with .npy> METHODS=DIV,engression,invDIV \
  Rscript experiments/vitaldb/run_vitaldb.R
INVDIV_QUICK=1 INVDIV_DATA=<folder> Rscript experiments/vitaldb/ipp/stage1_cnn_features.R
INVDIV_QUICK=1 INVDIV_DATA=<folder> Rscript experiments/vitaldb/ipp/stage2_ipp_fold.R 1,2,3
INVDIV_RESULTS=output/quick INVDIV_FIG_OUT=output/quick/figures Rscript figures/fig_vitaldb.R

# without VitalDB: synthetic files
Rscript experiments/vitaldb/make_synthetic_data.R output/synthetic_vitaldb
INVDIV_QUICK=1 INVDIV_DATA=output/synthetic_vitaldb METHODS=DIV,engression,invDIV \
  Rscript experiments/vitaldb/run_vitaldb.R

# paper figures from the stored results
Rscript figures/fig_vitaldb.R
```

Full run: `cluster/run_vitaldb.sh`. Output goes to `$INVDIV_OUTPUT/vitaldb/{invdiv,div_engression,ipp}`.
The per-segment prediction files and the IPP CNN features are derived from
VitalDB data row by row; keep them local.

Quick-mode wall time (Apple laptop, CPU, 12 cores, real data): `run_vitaldb.R`
with all three methods 66 s; IPP stage 1 51 s, stage 2 (3 folds) 22 s.

## Why the frozen `invDIVcnn` variant

The paper results for VitalDB were produced with this variant of the package
(plus `pa_inject.R` and `anneal_inject.R` at run time). For VitalDB-like
settings the main package in `invDIV/` does not give the same fit, so the
variant is kept unchanged here. It is loaded with `pkgload::load_all()` under
the package name `invDIV`. Its device choice is fixed: cuda if available, else
cpu (it ignores `INVDIV_DEVICE` and `options(invDIV.device)`; `INVDIV_DEVICE`
only sets the device of the CNN feature extractor). The injections replace
bindings in the loaded namespace only; `run_vitaldb.R` restores the original
bindings before fitting engression.

## Stored results and runtime of the paper runs

| Method | Stored in | Source run | Runtime |
|---|---|---|---|
| invDIV | `results/vitaldb/invdiv/` | `cv10_ppgraw_center2_pa_anneal_alpha0.05` (cluster, CUDA, 3 chains on 2 GPUs) | logs not available locally. From file times: one fold every 68-81 min per chain; last fold 01:33, first fold finished 21:55. Total start time not recorded. |
| DIV, engression | `results/vitaldb/div_engression/` | `cv10_ppgraw_center2` (cluster, CUDA) | not recorded |
| IPP | `results/vitaldb/ipp/` | `cv10_ppgraw_center2_ipp_grid2` (laptop) | logs: stage 1 (MPS, 10 folds) 2 h 18 min; stage 2 (CPU, 8 lambdas + final fit, 5 folds in parallel) about 37 min per fold, 73 min for 10 folds |

Notes on the stored files:
- `div_engression/` holds the original fold files of `cv10_ppgraw_center2`
  without its invDIV rows (an earlier invDIV configuration, not in the paper).
  All other values are byte-identical to the original files.
- IPP lambda: the paper run fitted the grid 0-1 (`lambda_selection_fold_*.csv`)
  and took 3, 10, 30, 100 from an earlier run with the same features, inner
  split and criterion; `lambda_selection_full_*.csv` holds the merged table.
  Re-selection over the 12 values gave the same lambda in all folds. The
  script here fits the 12 values in one run, so the initialisation seeds of
  lambda = 3, 10, 30, 100 differ from the paper run.
- The CNN features of IPP were refitted (MPS, different batch loop), so they
  differ from those of the other methods.
