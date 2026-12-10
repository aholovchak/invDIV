################################################################################
# (S2): environment-wise reference risk for the excess risk in the figures.
#
# In (S2) the outcome is not additive in the hidden variables, so the
# conditional distribution of Y given X differs across environments and no
# single predictor is optimal everywhere. As a reference we estimate, in each
# test environment e separately, the conditional distribution of Y given X
# with engression, using 5-fold cross-fitting on the test sample of e
# (3000 epochs). Its MSE and pinball losses are the "OracleLoss"; the figures
# show Loss(method) - OracleLoss.
#
# Ported from the original script excess_risk.R. That script set no seed;
# here the seed 2302 + round(1000 * e) is set per environment.
#
# Usage:  Rscript experiments/S1_S3/oracle_s2.R
# Output: <output>/S1_S3/S2/oracle_env_losses.csv
#         columns i, Metric, Tau, OracleLoss
# Quick mode: 2 folds, 200 epochs.
################################################################################

source("experiments/common/setup.R")
source("experiments/S1_S3/dgps.R")
suppressPackageStartupMessages(library(engression))

K <- if (QUICK) 2L else 5L
num_epochs <- if (QUICK) 200L else 3000L
lr <- 1e-3
nsample <- 500

base <- out_dir("S1_S3", "S2")
te <- read.csv(file.path(base, "data", "test.csv"), check.names = FALSE)
envs <- sort(unique(te$i))

oracle_env <- function(d) {
  X <- as.matrix(d[, grep("^X", names(d)), drop = FALSE])
  Y <- d$Y
  n <- nrow(d)
  fold <- sample(rep(seq_len(K), length.out = n))
  pm <- rep(NA_real_, n)
  pq <- matrix(NA_real_, n, length(TAU_VEC))
  for (k in seq_len(K)) {
    trk <- which(fold != k)
    tek <- which(fold == k)
    mod <- engression(X = X[trk, , drop = FALSE], Y = Y[trk], noise_dim = 10,
                      num_epochs = num_epochs, num_layer = 3, lr = lr,
                      standardize = TRUE, silent = TRUE)
    pm[tek] <- as.numeric(predict(mod, Xtest = X[tek, , drop = FALSE], type = "mean",
                                  nsample = nsample))
    pq[tek, ] <- as.matrix(predict(mod, Xtest = X[tek, , drop = FALSE], type = "quantile",
                                   quantiles = TAU_VEC, nsample = nsample))
  }
  e <- d$i[1]
  rbind(data.frame(i = e, Metric = "MSE", Tau = NA_real_, OracleLoss = mse_loss(Y, pm)),
        data.frame(i = e, Metric = "Pinball", Tau = TAU_VEC,
                   OracleLoss = vapply(seq_along(TAU_VEC), function(j)
                     pinball_loss(Y, pq[, j], TAU_VEC[j]), 0)))
}

out <- do.call(rbind, lapply(envs, function(e) {
  set.seed(SEED_DATA + round(1000 * e))
  torch_manual_seed(SEED_DATA + round(1000 * e))
  cat("  environment e =", e, "\n")
  oracle_env(te[te$i == e, ])
}))

write.csv(out, file.path(base, "oracle_env_losses.csv"), row.names = FALSE)
write_run_info(file.path(base, "run_info_oracle"),
               list(K = K, num_epochs = num_epochs, lr = lr, nsample = nsample,
                    seed = "2302 + round(1000 * e)"))
cat("Written:", file.path(base, "oracle_env_losses.csv"), "\n")
