#!/bin/bash
# Example launcher for the full VitalDB experiment (10-fold subject-wise CV).
# Set the environment variables named below (R_LIBS_USER, ...) for your system.
#
# Paper setup:
#   invDIV       alpha = 0.05, post-additive generator, annealed h noise,
#                epsh_dim = 10; folds split into 3 chains on 2 GPUs.
#   DIV, engression   one process (they do not depend on alpha).
#   IPP          stage 1 (CNN features) and stage 2 (lambda selection + fit), CPU.
# Folds whose files exist are skipped, so chains can share an output folder.
# The aggregation pass at the end only combines the fold files.
#
# Run from the repository root:  bash cluster/run_vitaldb.sh

set -euo pipefail

export R_LIBS_USER="${R_LIBS_USER:?set R_LIBS_USER to your R library}"      # R library with torch, dplyr, pkgload, RcppCNPy, coro
if [ -n "${TORCH_HOME:-}" ]; then export TORCH_HOME; fi   # optional: location of the libtorch backend
export INVDIV_DATA="${INVDIV_DATA:?set INVDIV_DATA to the folder with the .npy files}"    # folder with the three .npy files (data/README.md)
RSCRIPT=${RSCRIPT:-Rscript}
export INVDIV_OUTPUT=${INVDIV_OUTPUT:-output/full}

mkdir -p logs

# invDIV (paper run): 3 chains of folds.
INV="METHODS=invDIV ALPHA=0.05 GENERATOR=pa ANNEAL=1 EPSH_DIM=10"
( env $INV CUDA_VISIBLE_DEVICES=0 FOLDS=1,4,7,10 $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_invdiv_chain0.log 2>&1 ) &
( env $INV CUDA_VISIBLE_DEVICES=0 FOLDS=2,5,8    $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_invdiv_chain1.log 2>&1 ) &
( env $INV CUDA_VISIBLE_DEVICES=1 FOLDS=3,6,9    $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_invdiv_chain2.log 2>&1 ) &

# DIV and engression.
( env METHODS=DIV,engression CUDA_VISIBLE_DEVICES=1 \
    $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_div_engression.log 2>&1 ) &
wait

# Aggregation passes (all folds present: only combines the fold files).
env $INV $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_invdiv_aggregate.log 2>&1
env METHODS=DIV,engression $RSCRIPT experiments/vitaldb/run_vitaldb.R > logs/vdb_div_engression_aggregate.log 2>&1

# IPP baseline. Stage 1 on one device, then stage 2, 5 folds at a time, 2 threads each.
$RSCRIPT experiments/vitaldb/ipp/stage1_cnn_features.R > logs/vdb_ipp_stage1.log 2>&1
for k in 1 2 3 4 5; do
  $RSCRIPT experiments/vitaldb/ipp/stage2_ipp_fold.R $k 2 > logs/vdb_ipp_stage2_fold$k.log 2>&1 &
done
wait
for k in 6 7 8 9 10; do
  $RSCRIPT experiments/vitaldb/ipp/stage2_ipp_fold.R $k 2 > logs/vdb_ipp_stage2_fold$k.log 2>&1 &
done
wait

# Figures from the new results:
# INVDIV_RESULTS=$INVDIV_OUTPUT $RSCRIPT figures/fig_vitaldb.R
echo "VitalDB done"
