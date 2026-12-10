################################################################################
# (S4) Sigmoid benchmark: fit invDIV, DIV and engression.
#
# Data: experiments/S4/make_data.R (stored copy in results/S4/data/).
# Target: the interventional distribution of Y under do(X = x). On a grid of
# 1000 values of x we compare
#   - the estimated interventional mean with f0(x)             -> mse_mean
#   - the estimated tau-quantiles with f0(x) + qnorm(tau),
#     tau in {0.1, 0.5, 0.9}                                   -> mse_q10/q50/q90
# Means and quantiles of the estimated distribution are computed from
# NSAMPLE_PRED draws per grid point.
#
# Methods:
#   invDIV      invdiv() with the post-additive generator and annealed noise
#               in h (h_noise_anneal = 0.5), epsh_dim = 10, alpha = ALPHA.
#   DIV         div() of the vendored DistributionIV_MLP baseline.
#   engression  invdiv(alpha = 1, engression = TRUE): fits the conditional
#               distribution of Y given X only, without the instrument.
#
# Seeds: seed = 500000 + 1000 * m + 100 * n + r, with m = 1, 2, 3 for
# invDIV, DIV, engression, n the training sample size and r the run index.
# Example: invDIV, n = 1000, run 1 -> 601001. Used for set.seed() and
# torch_manual_seed().
#
# Environment variables (defaults = paper settings):
#   METHODS       comma separated subset of invDIV,DIV,engression
#                 (default: all three)
#   ALPHA         alpha of invDIV (default 0.01; paper also 0.001 and 0.1)
#   N_RUNS        runs per sample size (default 40)
#   NUM_EPOCHS    epochs (default 10000)
#   SAMPLE_SIZES  comma separated (default 1000,5000,10000)
#   NSAMPLE_PRED  draws per grid point for prediction (default 1000)
#   INVDIV_QUICK=1  quick check: 2 runs, n = 1000, 200 epochs
#   plus the variables of experiments/common/setup.R.
#
# Output (same file format as the stored results in results/S4/):
#   <INVDIV_OUTPUT>/S4/invDIV_alpha<ALPHA>/run_metrics/metrics_invDIV_n<n>_run<r>.csv
#   <INVDIV_OUTPUT>/S4/baselines/run_metrics/metrics_{DIV,engression}_n<n>_run<r>.csv
#   plus run_predictions/ (predictions on the grid) and run_info_<method>.txt
#   (settings, seeds, epochs, session information).
# Existing run files are skipped, so an interrupted run can be resumed.
#
# Usage (from the repository root):
#   Rscript experiments/S4/run_s4.R
#   INVDIV_QUICK=1 INVDIV_DEVICE=cpu Rscript experiments/S4/run_s4.R
################################################################################

source("experiments/common/setup.R")
load_invdiv()
load_div("MLP")

# ---- settings -----------------------------------------------------------------

env_int_vec <- function(name, default) {
  as.integer(strsplit(Sys.getenv(name, unset = default), ",")[[1]])
}

methods_to_run <- strsplit(Sys.getenv("METHODS", unset = "invDIV,DIV,engression"), ",")[[1]]
stopifnot(all(methods_to_run %in% c("invDIV", "DIV", "engression")))

alpha        <- as.numeric(Sys.getenv("ALPHA", unset = "0.01"))
n_runs       <- as.integer(Sys.getenv("N_RUNS", unset = if (QUICK) "2" else "40"))
num_epochs   <- as.integer(Sys.getenv("NUM_EPOCHS", unset = if (QUICK) "200" else "10000"))
sample_sizes <- env_int_vec("SAMPLE_SIZES", if (QUICK) "1000" else "1000,5000,10000")
nsample_pred <- as.integer(Sys.getenv("NSAMPLE_PRED", unset = "1000"))
lr <- 1e-3
quantile_levels <- c(0.1, 0.5, 0.9)
BASE_SEED <- 500000L

data_dir <- Sys.getenv("S4_DATA", unset = file.path("results", "S4", "data"))

settings <- list(methods = methods_to_run, alpha_invDIV = alpha, n_runs = n_runs,
                 num_epochs = num_epochs, sample_sizes = sample_sizes,
                 nsample_pred = nsample_pred, lr = lr, base_seed = BASE_SEED,
                 data_dir = data_dir,
                 device = getOption("invDIV.device", "auto"))
print(settings)

# ---- data ---------------------------------------------------------------------

train_data <- setNames(lapply(sample_sizes, function(n)
  read.csv(file.path(data_dir, paste0("sigmoid_train_n", n, ".csv")))), sample_sizes)
test_grid <- read.csv(file.path(data_dir, "sigmoid_test_grid.csv"))
Xtest <- matrix(test_grid$X, ncol = 1)

# ---- model fits ---------------------------------------------------------------

fit_one_model <- function(method, X, Z, Y) {
  if (method == "invDIV") {
    return(invdiv(X = X, Z = Z, Y = Y,
                  epsx_dim = 10, epsy_dim = 10, epsh_dim = 10,
                  alpha = alpha,
                  num_epochs = num_epochs, num_layer = 3, lr = lr,
                  standardize = TRUE, standardize_Z = TRUE,
                  generator = "post_additive", h_noise_anneal = 0.5,
                  full_batch_n = 10000))
  }
  if (method == "DIV") {
    # Arguments set to the defaults of the DistributionIV_MLP version used for
    # the paper (batch_size = 512, batches_per_epoch = 1, standardize_Z = FALSE).
    # The vendored version still trains on the full sample for n <= 10000;
    # see experiments/S4/README.md.
    return(div(X = X, Z = Z, Y = Y,
               epsx_dim = 10, epsy_dim = 10, epsh_dim = 10,
               num_epochs = num_epochs, num_layer = 3, lr = lr,
               batch_size = 512, batches_per_epoch = 1,
               standardize = TRUE, standardize_Z = FALSE))
  }
  if (method == "engression") {
    return(invdiv(X = X, Z = Z, Y = Y,
                  epsx_dim = 10, epsy_dim = 10, epsh_dim = 10,
                  alpha = 1,
                  num_epochs = num_epochs, num_layer = 3, lr = lr,
                  standardize = TRUE, standardize_Z = TRUE,
                  engression = TRUE, full_batch_n = 10000))
  }
  stop("Unknown method: ", method)
}

# Mean and quantiles of the estimated interventional distribution on the grid.
predict_mean_quantiles <- function(mod) {
  m <- as.numeric(predict(mod, Xtest = Xtest, type = "mean",
                          nsample = nsample_pred, drop = FALSE))
  q <- predict(mod, Xtest = Xtest, type = "quantile", quantiles = quantile_levels,
               nsample = nsample_pred, drop = FALSE)
  q <- if (length(dim(q)) == 3) q[, 1, ] else as.matrix(q)
  stopifnot(nrow(q) == nrow(Xtest), ncol(q) == length(quantile_levels))
  list(mean = m, q10 = q[, 1], q50 = q[, 2], q90 = q[, 3])
}

method_dir <- function(method) {
  if (method == "invDIV") out_dir("S4", paste0("invDIV_alpha", format(alpha)))
  else out_dir("S4", "baselines")
}

# ---- main loop ----------------------------------------------------------------

t_start <- Sys.time()
for (meth in methods_to_run) {
  d <- method_dir(meth)
  dir.create(file.path(d, "run_metrics"), showWarnings = FALSE)
  dir.create(file.path(d, "run_predictions"), showWarnings = FALSE)
  write_run_info(d, c(settings, list(method = meth)))
  file.rename(file.path(d, "run_info.txt"), file.path(d, paste0("run_info_", meth, ".txt")))

  for (n in sample_sizes) {
    dat <- train_data[[as.character(n)]]
    X <- matrix(dat$X, ncol = 1); Z <- matrix(dat$Z, ncol = 1); Y <- matrix(dat$Y, ncol = 1)

    for (r in seq_len(n_runs)) {
      tag <- paste0(meth, "_n", n, "_run", r, ".csv")
      metric_file <- file.path(d, "run_metrics", paste0("metrics_", tag))
      pred_file <- file.path(d, "run_predictions", paste0("pred_", tag))
      if (file.exists(metric_file) && file.exists(pred_file)) {
        cat("[skip]", meth, "n =", n, "run =", r, "\n"); next
      }

      seed <- BASE_SEED + 1000L * match(meth, c("invDIV", "DIV", "engression")) + 100L * n + r
      set.seed(seed)
      torch_manual_seed(seed)
      cat("\n==== ", meth, " | n = ", n, " | run ", r, "/", n_runs, " | seed ", seed,
          " ====\n", sep = "")

      mod <- fit_one_model(meth, X, Z, Y)
      pred <- predict_mean_quantiles(mod)

      mse_q <- c(mse_loss(test_grid$q10, pred$q10),
                 mse_loss(test_grid$q50, pred$q50),
                 mse_loss(test_grid$q90, pred$q90))
      metrics <- data.frame(method = meth, n_train = n, run = r, seed = seed,
                            mse_mean = mse_loss(test_grid$h_true, pred$mean),
                            mse_q10 = mse_q[1], mse_q50 = mse_q[2], mse_q90 = mse_q[3],
                            mean_mse_quantile = mean(mse_q))
      preds <- data.frame(method = meth, n_train = n, run = r, seed = seed,
                          X = test_grid$X, h_true = test_grid$h_true,
                          q10_true = test_grid$q10, q50_true = test_grid$q50,
                          q90_true = test_grid$q90,
                          pred_mean = pred$mean, pred_q10 = pred$q10,
                          pred_q50 = pred$q50, pred_q90 = pred$q90)
      write.csv(metrics, metric_file, row.names = FALSE)
      write.csv(preds, pred_file, row.names = FALSE)
      print(metrics)
      rm(mod); gc()
    }
  }
}
cat("\nS4 finished. Wall time:",
    format(round(difftime(Sys.time(), t_start, units = "mins"), 2)), "\n")
cat("Results in", file.path(OUTPUT_ROOT, "S4"), "\n")
