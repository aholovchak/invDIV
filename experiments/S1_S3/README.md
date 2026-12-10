# (S1)–(S3) Synthetic data

All commands are run from the repository root.

## Model

In each environment `e`, the hidden variables `U1, U2 ~ N(0, 1)` are
independent of the exogenous variable `Z`, and only the distribution of `Z`
depends on `e`.

- (S1), (S2): `Z ~ N(0.2 (e - 1), 1/e)`, `X1 = Z + U1`, `X2 = Z + U2`.
  - (S1) `Y = 4 tanh(3 X1 + X2) + U1 - 2 U2 + eps_Y` (additive noise).
  - (S2) `Y = log(1 + exp(3 X1 + X2 + U1 - 2 U2 + eps_Y))` (non-additive).
- (S3): `Z` is 10-dimensional, `Z ~ N(0.25 (e - 1) v, I)`, and
  `X1 = r(Z) + U1`, `X2 = r(Z) + U2` for a fixed non-linear map `r`. The
  outcome is as in (S1).

Training sample: `n = 5000` from `e = 1`. Test samples: `n = 5000` from each
`e` in {0.25, 1, 3, 5, 10, 15, 20, 25}. The code is in `dgps.R`.

`make_data.R` reproduces the stored training and test samples of the paper
(checked: (S1), (S2) identical; (S3) identical up to 1e-14, the precision of
the CSV files).

## Methods and losses

| method | script | output |
|---|---|---|
| invDIV (post-additive f in (S1), (S3); unrestricted f in (S2); h noise annealed) | `run_invdiv.R` | `losses_invDIV_alpha<a>.csv` |
| invDIV without encoder for Z ((S3) only, shown in the (S3) figure) | `run_invdiv.R S3 0.01 noenc` | `losses_invDIV_alpha0.01_noenc.csv` |
| DIV, engression, causal (oracle) predictor | `run_baselines.R` | `losses_baselines.csv` |
| HSIC-X, HSIC-X-pen (Python) | `hsicx_s1_s3.py` | `losses_hsic.csv` |
| (S2) environment-wise reference for the excess risk | `oracle_s2.R` | `oracle_env_losses.csv` |

For every run and test environment we record the MSE of the predicted
conditional mean and the pinball loss of the predicted tau-quantiles,
tau in {0.1, 0.5, 0.9}. HSIC-X gives a mean only.

Settings: 10 runs, 5000 epochs, learning rate 1e-3, noise dimensions 10,
3 layers, 500 draws per prediction. Masking probability alpha = 0.01 in the
main figures; 0.001, 0.01, 0.1 in the appendix. Seeds: data 2302 + 1 (training)
and 2302 + 100 + round(1000 e) (test); run b uses 777 + b.

## Reproduce

Quick check (2 runs, 200 epochs, n = 500, CPU; a few minutes per setting):

    INVDIV_QUICK=1 INVDIV_DEVICE=cpu bash experiments/S1_S3/run_all.sh
    INVDIV_RESULTS=output/quick Rscript figures/fig_s1_s3.R

Full run (paper settings):

    bash experiments/S1_S3/run_all.sh                   # writes output/full/S1_S3
    INVDIV_RESULTS=output/full Rscript figures/fig_s1_s3.R

Figures from the stored paper results (`results/S1_S3`):

    Rscript figures/fig_s1_s3.R

Checked: from the stored results, the figure script rebuilds the input
tables of the paper figures exactly ((S1), (S3): identical losses; (S2):
identical excess risks up to 1e-13), and the figures look identical.

## Runtime of the full run

From the logs of the paper runs (Apple M4 Pro, torch on the Apple GPU (MPS),
three settings in parallel): one invDIV fit with evaluation takes 5.5 min in
(S1), 4.4 min in (S2) and 6.2 min in (S3). So 10 runs x 3 values of alpha take
about 2.5–3 h per setting. The baselines of (S3) took 6.5 min per run
(DIV and engression together). Runtimes of HSIC-X and of `oracle_s2.R` were
not recorded.

## Reproducibility of random numbers

The paper runs of invDIV in (S1)–(S3) used the Apple GPU (MPS). On MPS,
`torch_manual_seed()` does not make training reproducible: two fits with the
same seed give different results. So a rerun gives new draws of the same
estimators, not identical numbers. On CPU, fits are reproducible: the invDIV
package of this repository gives the same losses and predictions, to the last
digit, as the code used for the paper (checked on CPU with matched seeds). Use
`INVDIV_DEVICE=cpu` for reproducible numbers.

The (S1) and (S2) baselines DIV, engression and causal come from an earlier
version of the experiment runner (same data, seeds and settings). In (S2) the
stored reference losses (`oracle_env_losses.csv`) were computed without a
seed; `oracle_s2.R` now sets one.
