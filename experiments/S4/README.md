# (S4) Sigmoid benchmark

All commands are run from the repository root.

## Model

For each observation, `(e, V, W)` is Gaussian with unit variances,
`Cov(e, V) = 0.5` and `W` independent of `(e, V)`. Then

    X = Phi((W + V) / sqrt(2)),   Z = Phi(W),   Y = f0(X) + e,
    f0(x) = log(|16x - 8| + 1) sign(x - 1/2).

`e` is correlated with `V`, so the conditional distribution of `Y` given `X`
differs from the interventional distribution. Under `do(X = x)` we have
`Y = f0(x) + e`, `e ~ N(0, 1)`. So the interventional mean is `f0(x)` and the
interventional tau-quantile is `f0(x) + qnorm(tau)`.

Training samples of size n in {1000, 5000, 10000}; test grid of 1000 equally
spaced points in [0, 1].

## Files

| file | what it does |
|---|---|
| `make_data.R` | generates the training samples (seed `10000 + n`) and the test grid |
| `run_s4.R` | fits invDIV, DIV and engression; writes one metrics file per run |
| `hsicx_s4.py` | HSIC-X and HSIC-X-pen baselines (Python, needs the upstream HSIC-X code) |
| `../../figures/fig_s4.R` | figures `s4_mean.pdf`, `s4_quantile.pdf`, `s4_mean_alpha.pdf`, `s4_quantile_alpha.pdf` |
| `../../cluster/run_s4.sh` | example launcher of the full run (placeholders for paths) |

Stored results of the paper (read by `fig_s4.R` by default):

    results/S4/data/                           training samples and test grid
    results/S4/invDIV_alpha{0.001,0.01,0.1}/run_metrics/
    results/S4/baselines/run_metrics/          DIV and engression
    results/S4/hsic_sigmoid_results.csv        HSIC-X and HSIC-X-pen

`make_data.R` reproduces the four CSV files in `results/S4/data/` byte for byte
(checked with R 4.6.2).

## What is measured

For each method, sample size and run, the estimated interventional
distribution is evaluated on the test grid with 1000 draws per grid point:

- `mse_mean`: mean over the grid of the squared difference between the
  estimated interventional mean and `f0(x)`;
- `mse_q10`, `mse_q50`, `mse_q90`: the same for the tau-quantiles,
  tau in {0.1, 0.5, 0.9}.

HSIC-X estimates only `f0`; its `mse` is the analogue of `mse_mean`.

## Settings (paper)

| | invDIV | DIV | engression |
|---|---|---|---|
| function | `invdiv()` | `div()` (DistributionIV_MLP) | `invdiv(engression = TRUE)` |
| alpha | 0.01 (main), 0.001, 0.1 (supplement) | – | 1 |
| generator | `post_additive`, `h_noise_anneal = 0.5` | – | unrestricted f |
| noise dims | epsx = epsy = epsh = 10 | 10, 10, 10 | 10, 10, 10 |
| layers / width | 3 / 100 | 3 / 100 | 3 / 100 |
| epochs, lr | 10000, 1e-3 | 10000, 1e-3 | 10000, 1e-3 |
| batches | full sample (n <= 10000) | see below | full sample |
| standardize X, Y / Z | yes / yes | yes / no | yes / yes |

40 runs per sample size. Seeds: `500000 + 1000 m + 100 n + r` with
`m = 1, 2, 3` for invDIV, DIV, engression, sample size `n`, run `r`
(e.g. invDIV, n = 1000, run 1: 601001). HSIC-X: `777 + 10000 n + r`.

The paper's invDIV results were produced with the original package plus the
post-additive and annealing patches (`experiments_pa/pa_inject.R`,
`anneal_inject.R`). The repository package with `generator = "post_additive"`
and `h_noise_anneal = 0.5` gives identical losses and predictions on CPU with
matched seeds, so `run_s4.R` uses the package arguments.

## Full run

    bash cluster/run_s4.sh                 # after filling in the placeholders
    # or one job at a time, e.g.
    METHODS=invDIV ALPHA=0.01 Rscript experiments/S4/run_s4.R
    METHODS=DIV,engression   Rscript experiments/S4/run_s4.R
    HSICX_DIR=/path/to/HSIC-X python experiments/S4/hsicx_s4.py
    INVDIV_RESULTS=output/full Rscript figures/fig_s4.R

Runtime of the full run. invDIV: about 10 minutes per run for n = 1000 and
5000, 10 to 19 minutes per run for n = 10000, about 20.5 hours for the 120
runs of one alpha (one GPU per alpha, three jobs in parallel). Source: file
modification times of the cluster result files of 1 to 2 December 2026
(`experiments_pa/S4/results/causal_results_quantile_mse_pa_anneal_alpha*/run_metrics`).
DIV, engression and HSIC-X: unknown (no logs; the stored files carry copy
times only).

## Quick check

    INVDIV_QUICK=1 INVDIV_DEVICE=cpu Rscript experiments/S4/run_s4.R
    INVDIV_RESULTS=output/quick Rscript figures/fig_s4.R

Quick mode: all three methods, 2 runs, n = 1000, 200 epochs, alpha = 0.01.
It took 52 seconds on a Mac CPU. The quick figures contain only invDIV at
alpha = 0.01, DIV and engression; missing alphas and HSIC-X are skipped.
200 epochs are far too few for the losses to be comparable to the paper.

## DIV baseline: differences to the version used for the paper

The paper's DIV results (`results/S4/baselines`) were computed on the cluster
with an older DistributionIV_MLP. The vendored copy in `baselines/` differs:

1. Defaults: `standardize_Z` is `TRUE` (old: `FALSE`); `batches_per_epoch` is
   `NULL` (old: `1`). `run_s4.R` passes `standardize_Z = FALSE`,
   `batch_size = 512`, `batches_per_epoch = 1`, the old defaults.
2. Mini-batches: in the old version each epoch used one random subsample of
   512 observations (since n > 512). The vendored `make_batches()` has a new
   argument `full_batch_n = 10000` that `divfit()` does not pass on, so every
   sample with n <= 10000 is used in full in every epoch. This cannot be
   changed through arguments of `div()`. Hence the refit of DIV trains on the
   full sample, while the paper's DIV trained on subsamples of size 512
   (the quick-mode log shows "Training DIV model with full-batch").
3. New encoder arguments (`z_encoder_type_g`, `x_encoder_type_f`,
   `use_bn_*`, `warn_dim_threshold`). Their defaults (`"none"`) give the same
   network as the old version for one-dimensional X and Z.

So a refit of DIV with the vendored code does not reproduce the stored DIV
results, even with matched seeds: the stochastic gradient steps differ
(full sample instead of subsamples), and the random number streams differ as
well. Exact agreement would need the old `make_batches()`.

The paper's engression results were computed with the earlier invDIV code
(`invDIV_NEW` on the cluster) through `invdiv(engression = TRUE)`; with
`engression = TRUE` the generator is the unrestricted f, as in the repository
package.

## Notes

- In `results/S4/invDIV_alpha0.01`, the files of n = 5000, runs 1 to 4 all
  carry the same modification time, about the start of the job (the other
  files are about 10 minutes apart, n = 5000 run 5 follows n = 1000 run 40).
  The job skips existing files, so these four runs were probably computed by
  an earlier job. The seeds in the files match the seed
  scheme; whether the other settings were the same cannot be checked from
  the files.
- The stored invDIV metrics files also contain diagnostics of the estimated
  Ṽ (`epsh_dim`, `vt_*`). `run_s4.R` does not compute them; the figures do not
  use them.
- The positions of the jittered points are random; `fig_s4.R` fixes them with
  `set.seed(1)`, so they differ from the paper figure. Boxes and points are
  otherwise the same.
