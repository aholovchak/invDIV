################################################################################
# (S1)-(S3): baselines DIV, engression and the causal (oracle) predictor.
#
#   DIV         distributional IV model of Holovchak et al. (vendored package
#               baselines/DistributionIV_MLP); estimates the interventional
#               distribution of Y under do(X = x).
#   Engression  distributional regression of Y on X (CRAN package
#               'engression'); estimates the conditional distribution of Y
#               given X in the training environment.
#   Causal      mean and quantiles of the true interventional distribution
#               of Y under do(X = x), computed from the DGP (by simulation in
#               (S1) and (S2), in closed form in (S3)).
#
# Same samples, seeds (777 + run) and network settings as invDIV.
#
# Usage:  Rscript experiments/S1_S3/run_baselines.R <S1|S2|S3>
# Output: <output>/S1_S3/<S>/losses_baselines.csv
#         columns run, i, metric, tau, DIV, Engression, Causal
# Full mode: B = 10 runs, 5000 epochs. Quick mode: B = 2 runs, 200 epochs.
#
# Provenance of the stored results (results/S1_S3): in (S3) they were made
# with the same code as here. In (S1) and (S2) they come from an earlier
# version of the experiment runner with the same data, seeds and settings.
# A refit gives new draws of the same estimators, not identical numbers
# (see README, "Reproducibility of random numbers").
################################################################################

source("experiments/common/setup.R")
source("experiments/S1_S3/dgps.R")
suppressPackageStartupMessages(library(engression))
load_div("MLP")

S <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(S %in% names(SETTINGS))
cfg <- SETTINGS[[S]]

B <- if (QUICK) 2L else 10L
num_epochs <- if (QUICK) 200L else 5000L
lr <- 1e-3
nsample <- 500

base <- out_dir("S1_S3", S)
data_dir <- file.path(base, "data")
if (!file.exists(file.path(data_dir, "train.csv"))) {
  stop("No data in ", data_dir, ". Run make_data.R ", S, " first.", call. = FALSE)
}
out_csv <- file.path(base, "losses_baselines.csv")

read_xyz <- function(path) {
  d <- read.csv(path, check.names = FALSE)
  list(i = d$i,
       X = as.matrix(d[, grep("^X", names(d)), drop = FALSE]),
       Z = as.matrix(d[, grep("^Z", names(d)), drop = FALSE]),
       Y = d$Y)
}
tr <- read_xyz(file.path(data_dir, "train.csv"))
te <- read_xyz(file.path(data_dir, "test.csv"))
envs <- sort(unique(te$i))

write_run_info(file.path(base, "run_info_baselines"),
               list(setting = S, B = B, num_epochs = num_epochs, lr = lr, nsample = nsample,
                    seed_train = "777 + run",
                    DIV_encoder = paste(names(cfg$encoder_DIV), unlist(cfg$encoder_DIV),
                                        sep = "=", collapse = "; ")))

done_runs <- if (file.exists(out_csv)) unique(read.csv(out_csv)$run) else integer(0)
cat(sprintf("[%s | DIV, Engression, Causal | B = %d | epochs = %d] -> %s\n",
            S, B, num_epochs, out_csv))

for (b in setdiff(seq_len(B), done_runs)) {
  t0 <- Sys.time()
  set.seed(SEED_TRAIN + b)
  torch_manual_seed(SEED_TRAIN + b)

  engr_mod <- engression(X = tr$X, Y = tr$Y, noise_dim = 10, num_epochs = num_epochs,
                         num_layer = 3, lr = lr, standardize = TRUE, silent = TRUE)
  div_mod <- do.call(div, c(list(
    X = tr$X, Z = tr$Z, Y = tr$Y,
    epsx_dim = 10, epsy_dim = 10, epsh_dim = 10,
    num_epochs = num_epochs, num_layer = 3, lr = lr,
    standardize = TRUE, standardize_Z = TRUE, silent = TRUE), cfg$encoder_DIV))

  rows <- list()
  for (e in envs) {
    idx <- which(te$i == e)
    Xt <- te$X[idx, , drop = FALSE]
    Yt <- te$Y[idx]
    eng_m <- as.numeric(predict(engr_mod, Xtest = Xt, type = "mean", nsample = nsample))
    eng_q <- as.matrix(predict(engr_mod, Xtest = Xt, type = "quantile",
                               quantiles = TAU_VEC, nsample = nsample))
    div_m <- as.numeric(predict(div_mod, Xtest = Xt, type = "mean", nsample = nsample))
    div_q <- as.matrix(predict(div_mod, Xtest = Xt, type = "quantile",
                               quantiles = TAU_VEC, nsample = nsample))
    orc <- cfg$oracle(Xt, tau_vec = TAU_VEC)
    rows[[length(rows) + 1]] <- data.frame(
      run = b, i = e, metric = "MSE", tau = NA_real_,
      DIV = mse_loss(Yt, div_m), Engression = mse_loss(Yt, eng_m),
      Causal = mse_loss(Yt, as.numeric(orc$mean)))
    for (j in seq_along(TAU_VEC)) {
      tau <- TAU_VEC[j]
      rows[[length(rows) + 1]] <- data.frame(
        run = b, i = e, metric = "Pinball", tau = tau,
        DIV = pinball_loss(Yt, div_q[, j], tau),
        Engression = pinball_loss(Yt, eng_q[, j], tau),
        Causal = pinball_loss(Yt, as.matrix(orc$quantiles)[, j], tau))
    }
  }
  out <- do.call(rbind, rows)
  write.table(out, out_csv, sep = ",", row.names = FALSE,
              col.names = !file.exists(out_csv), append = file.exists(out_csv))
  cat(sprintf("  run %d done (%.1f min)\n", b,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
cat("Finished.\n")
