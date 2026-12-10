#!/bin/bash
# Example launcher for the full (S4) sigmoid benchmark on a GPU machine.
# Set the environment variables named below (R_LIBS_USER, ...) for your system.
#
# Paper setup: invDIV with alpha in {0.01, 0.001, 0.1}, one GPU per alpha,
# 40 runs x n in {1000, 5000, 10000}, 10000 epochs. DIV and engression
# (do not depend on alpha) run once. HSIC-X runs separately (Python).
#
# Run from the repository root:  bash cluster/run_s4.sh

set -euo pipefail

export R_LIBS_USER="${R_LIBS_USER:?set R_LIBS_USER to your R library}"      # R library with torch, dplyr, pkgload, ...
if [ -n "${TORCH_HOME:-}" ]; then export TORCH_HOME; fi   # optional: location of the libtorch backend
RSCRIPT=${RSCRIPT:-Rscript}
export INVDIV_OUTPUT=${INVDIV_OUTPUT:-output/full}
COMMON="N_RUNS=40 NUM_EPOCHS=10000 SAMPLE_SIZES=1000,5000,10000"

mkdir -p logs
i=0
for A in 0.01 0.001 0.1; do
  ( env $COMMON CUDA_VISIBLE_DEVICES=$i METHODS=invDIV ALPHA=$A \
      $RSCRIPT experiments/S4/run_s4.R > logs/s4_invDIV_alpha$A.log 2>&1 ) &
  i=$((i+1))
done
( env $COMMON CUDA_VISIBLE_DEVICES=$i METHODS=DIV,engression \
    $RSCRIPT experiments/S4/run_s4.R > logs/s4_baselines.log 2>&1 ) &
wait

# HSIC-X (needs the upstream HSIC-X code, see experiments/S4/hsicx_s4.py):
# HSICX_DIR=<path/to/HSIC-X> python experiments/S4/hsicx_s4.py > logs/s4_hsicx.log 2>&1

# Figures from the new results:
# INVDIV_RESULTS=$INVDIV_OUTPUT $RSCRIPT figures/fig_s4.R
echo "S4 done"
