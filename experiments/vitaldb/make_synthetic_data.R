################################################################################
# SYNTHETIC stand-in for the VitalDB files. NOT VitalDB data.
#
# Writes three small .npy files with the same names, shapes (up to the number
# of rows) and types as the real data, so that the pipeline can be smoke-tested
# without access to VitalDB. Results on these files mean nothing.
#
# Run from the repository root:
#   Rscript experiments/vitaldb/make_synthetic_data.R [out_dir]
# (default out_dir: output/synthetic_vitaldb), then e.g.
#   INVDIV_QUICK=1 INVDIV_DATA=output/synthetic_vitaldb \
#     Rscript experiments/vitaldb/run_vitaldb.R
#
# Model: subject s has a latent level v_s ~ N(0, 1) and a heart rate r_s.
# Segment t of subject s is a 10 s pulse wave (1250 samples, 125 Hz) with
# amplitude a_st = 1 + 0.3 v_s + 0.2 u_st, u_st ~ N(0, 1), plus N(0, 0.1^2) noise.
# CO_st = 5 + 1.5 a_st + 0.5 v_s + N(0, 0.3^2).
################################################################################

suppressPackageStartupMessages(library(RcppCNPy))

args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args) > 0) args[1] else file.path("output", "synthetic_vitaldb")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

set.seed(20260101)
n_subjects <- 12
L <- 1250
fs <- 125
tt <- (seq_len(L) - 1) / fs

caseid <- integer(0); X <- list(); Y <- numeric(0)
for (s in seq_len(n_subjects)) {
  n_s <- sample(40:80, 1)
  v <- rnorm(1)
  rate <- runif(1, 1.0, 1.6)                 # beats per second
  u <- rnorm(n_s)
  a <- 1 + 0.3 * v + 0.2 * u
  wave <- sin(2 * pi * rate * tt) + 0.4 * sin(4 * pi * rate * tt + 0.5)
  Xs <- outer(a, wave) + matrix(rnorm(n_s * L, sd = 0.1), n_s, L) + 50 + 5 * v
  X[[s]] <- Xs
  Y <- c(Y, 5 + 1.5 * a + 0.5 * v + rnorm(n_s, sd = 0.3))
  caseid <- c(caseid, rep(1000L + s, n_s))  # synthetic ids, not VitalDB caseids
}
X <- do.call(rbind, X)

npySave(file.path(out, "X_papagei_PPG.npy"), X)
npySave(file.path(out, "Y_papagei_COraw.npy"), matrix(Y, ncol = 1))
npySave(file.path(out, "caseid_papagei_raw.npy"), as.numeric(caseid))
writeLines(c("SYNTHETIC DATA - not VitalDB. Written by experiments/vitaldb/make_synthetic_data.R.",
             paste("rows:", nrow(X), "| subjects:", n_subjects, "| segment length:", L)),
           file.path(out, "README_SYNTHETIC.txt"))
cat("Synthetic data (not VitalDB) written to", out, "| rows", nrow(X), "\n")
