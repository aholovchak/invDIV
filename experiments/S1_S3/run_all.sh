#!/usr/bin/env bash
# (S1)-(S3): all R parts of the experiment (data, invDIV for three alphas,
# invDIV without encoder in (S3), baselines, (S2) reference losses).
# HSIC-X (Python) is run separately, see baselines/hsicx/README.md.
#
# Run from the repository root. Quick check: INVDIV_QUICK=1 INVDIV_DEVICE=cpu.
# The three settings run in parallel; logs in <output>/S1_S3/<S>/log.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${INVDIV_OUTPUT:-output/$([ "${INVDIV_QUICK:-0}" = 1 ] && echo quick || echo full)}

run_setting () {
  S=$1
  mkdir -p "$OUT/S1_S3/$S"
  {
    Rscript experiments/S1_S3/make_data.R "$S"
    for a in 0.01 0.001 0.1; do Rscript experiments/S1_S3/run_invdiv.R "$S" "$a"; done
    if [ "$S" = S3 ]; then Rscript experiments/S1_S3/run_invdiv.R S3 0.01 noenc; fi
    Rscript experiments/S1_S3/run_baselines.R "$S"
    if [ "$S" = S2 ]; then Rscript experiments/S1_S3/oracle_s2.R; fi
  } > "$OUT/S1_S3/$S/log.txt" 2>&1
  echo "$S finished"
}

for S in S1 S2 S3; do run_setting "$S" & done
wait
echo "All (S1)-(S3) runs finished. Output in $OUT/S1_S3"
