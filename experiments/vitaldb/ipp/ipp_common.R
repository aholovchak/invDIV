################################################################################
# ipp_common.R
#
# Settings and helpers for the IPP baseline (invariant prediction by penalising
# the variance of the environment risks) on the VitalDB 10-fold subject-wise CV.
# Sourced by stage1_cnn_features.R and stage2_ipp_fold.R. Run from the
# repository root.
#
# Everything that is not IPP-specific (preprocessing, fold map, CNN feature
# extractor, f-network, standardisation, prediction, smoothing, metrics) is the
# same as in experiments/vitaldb/run_vitaldb.R for engression. Only the loss of
# the feature-space model differs:
#
#   engression:  minimise  ES(batch)
#   IPP:         minimise  mean_e R_e + lambda * Var_e(R_e)
#
# where R_e is the energy score (= CRPS for one-dimensional Y) of the generative
# model f(U, H_noise, eps_Y) on environment (subject) e, as in
# functions/ipp_nn.py::loss_crps of github.com/AlexanderHenzi/IPP
# (unbiased variance across environments).
#
# Environment variables (besides those of experiments/common/setup.R):
#   IPP_LAMBDA_GRID   comma list of lambda values
#                     (default 0,0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100)
#   INVDIV_QUICK=1    first 12 subjects, 3 folds, 2 CNN epochs, 20 epochs, lambda in {0, 1}
################################################################################

source(file.path("experiments", "common", "setup.R"))

suppressPackageStartupMessages({
  library(RcppCNPy)
  library(dplyr)
  library(tidyr)
})

env_or <- function(name, default) {
  v <- Sys.getenv(name, unset = "")
  if (nzchar(v)) v else default
}

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------

INVDIV_DIR <- file.path("experiments", "vitaldb", "invDIVcnn")
DATA_DIR <- DATA_ROOT
# Fold map of the stored paper run; the re-derived fold map is checked against it.
REF_FOLD_MAP <- file.path("results", "vitaldb", "div_engression", "fold_map.csv")
RESULTS_DIR <- out_dir("vitaldb", "ipp")
FEATURE_DIR <- file.path(RESULTS_DIR, "cnn_features")
dir.create(FEATURE_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Settings as in run_vitaldb.R (engression)
# ------------------------------------------------------------------------------

CENTER <- TRUE
K_FOLDS <- if (QUICK) 3L else 10L
FOLD_SEED <- 2026L
NORM_TAG <- "ppgCNNfeatures_subjectCenterX_centerY"
TARGET_PREP <- "center_first_smooth_for_metrics"
QUICK_SUBJECTS <- 12L

EMA_WIN <- 16
ppg_emb_dim <- 64
epsy_dim <- 10
h_dim <- 32
x_emb_dim_f <- ppg_emb_dim
hidden_dim <- 64
num_layer <- 2

batch_size <- 256
batches_per_epoch <- 5
lr <- 1e-3
num_epochs <- if (QUICK) 20 else 10000   # 10000 epochs = 50,000 Adam steps, as engression

cnn_batch_size <- 128
cnn_max_epochs <- if (QUICK) 2 else 100
cnn_lr <- 3e-4
cnn_weight_decay <- 1e-4
cnn_base_channels <- 32
cnn_hidden_dim <- 64
cnn_dropout <- 0.10

nsample_pred <- 100
pred_batch_size <- 2048
pred_quantiles <- c(0.1, 0.5, 0.9)

BASE_SEED <- 1
IPP_METHOD_INDEX <- 4         # DIV = 1, engression = 2, invDIV = 3 in run_vitaldb.R

# ------------------------------------------------------------------------------
# IPP-specific settings
# ------------------------------------------------------------------------------

# Each mini-batch of 256 = IPP_ENVS_PER_BATCH subjects x IPP_ROWS_PER_ENV rows,
# so the per-environment risks R_e (and their variance) are estimated in every
# step while the batch size / number of steps / optimiser match engression.
IPP_ENVS_PER_BATCH <- 16L
IPP_ROWS_PER_ENV <- 16L
stopifnot(IPP_ENVS_PER_BATCH * IPP_ROWS_PER_ENV == batch_size)

# lambda grid (the IPP repository uses 0..100 for the NN variant)
LAMBDA_GRID <- as.numeric(strsplit(env_or(
  "IPP_LAMBDA_GRID",
  if (QUICK) "0,1" else "0,0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100"), ","
)[[1]])

# inner leave-subjects-out validation for lambda
INNER_VAL_FRAC <- 0.25
INNER_CVAR_LEVEL <- 0.5       # criterion: mean of worst 50% validation subjects' nCRPS

# ------------------------------------------------------------------------------
# Helpers (as in run_vitaldb.R)
# ------------------------------------------------------------------------------

set_all_seeds <- function(seed) {
  set.seed(seed)
  try(torch::torch_manual_seed(seed), silent = TRUE)
}

ema_causal_1d <- function(x, win = 16) {
  x <- as.numeric(x)
  if (win <= 1 || length(x) == 0) return(x)
  alpha <- 2 / (win + 1)
  y <- numeric(length(x))
  y[1] <- x[1]
  if (length(x) > 1) {
    for (i in 2:length(x)) y[i] <- alpha * x[i] + (1 - alpha) * y[i - 1]
  }
  y
}

smooth_by_subject <- function(y, subject_id, win = 16) {
  y <- as.numeric(y)
  y_smooth <- numeric(length(y))
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    y_smooth[idx] <- ema_causal_1d(y[idx], win = win)
  }
  y_smooth
}

subjectwise_center_vector <- function(y, subject_id) {
  y <- as.numeric(y)
  y_centered <- y
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    y_centered[idx] <- y[idx] - mean(y[idx], na.rm = TRUE)
  }
  y_centered
}

subjectwise_center_matrix_allvalues <- function(M, subject_id) {
  M <- as.matrix(M)
  M_centered <- M
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    Xs <- M[idx, , drop = FALSE]
    M_centered[idx, ] <- Xs - mean(Xs, na.rm = TRUE)
  }
  M_centered
}

pinball_loss <- function(y, q, tau) {
  u <- as.numeric(y) - as.numeric(q)
  mean(pmax(tau * u, (tau - 1) * u), na.rm = TRUE)
}

compute_subject_metric <- function(y_true_smooth, y_pred_mean_smooth,
                                   y_pred_q10_smooth, y_pred_q50_smooth,
                                   y_pred_q90_smooth, caseid, model_name,
                                   norm_tag) {
  out <- lapply(sort(unique(caseid)), function(cid) {
    idx <- which(caseid == cid)
    yt <- as.numeric(y_true_smooth[idx])
    yp <- as.numeric(y_pred_mean_smooth[idx])
    q10 <- as.numeric(y_pred_q10_smooth[idx])
    q50 <- as.numeric(y_pred_q50_smooth[idx])
    q90 <- as.numeric(y_pred_q90_smooth[idx])

    mse <- mean((yt - yp)^2, na.rm = TRUE)
    var_y <- var(yt, na.rm = TRUE)
    sd_y <- sd(yt, na.rm = TRUE)
    nmse <- if (is.na(var_y) || var_y <= 0) NA_real_ else mse / var_y

    pinball_10 <- pinball_loss(yt, q10, tau = 0.10)
    pinball_50 <- pinball_loss(yt, q50, tau = 0.50)
    pinball_90 <- pinball_loss(yt, q90, tau = 0.90)
    nz <- function(p) if (is.na(sd_y) || sd_y <= 0) NA_real_ else p / sd_y
    npinball_10 <- nz(pinball_10)
    npinball_50 <- nz(pinball_50)
    npinball_90 <- nz(pinball_90)

    data.frame(
      caseid = cid, model = model_name, norm = norm_tag, n = length(idx),
      mse = mse, var_y = var_y, sd_y = sd_y, nmse = nmse,
      pinball_10 = pinball_10, pinball_50 = pinball_50, pinball_90 = pinball_90,
      pinball_mean = mean(c(pinball_10, pinball_50, pinball_90), na.rm = TRUE),
      npinball_10 = npinball_10, npinball_50 = npinball_50, npinball_90 = npinball_90,
      npinball_mean = mean(c(npinball_10, npinball_50, npinball_90), na.rm = TRUE)
    )
  })
  bind_rows(out)
}

# ------------------------------------------------------------------------------
# Data + fold map
# ------------------------------------------------------------------------------

# Rows used: all, or in quick mode those of the first QUICK_SUBJECTS subjects.
rows_used <- function(caseid) {
  if (QUICK) which(caseid %in% sort(unique(caseid))[seq_len(QUICK_SUBJECTS)])
  else seq_along(caseid)
}

load_targets <- function() {
  Y_raw <- matrix(npyLoad(file.path(DATA_DIR, "Y_papagei_COraw.npy")), ncol = 1)
  caseid <- as.integer(npyLoad(file.path(DATA_DIR, "caseid_papagei_raw.npy")))
  keep <- rows_used(caseid)
  Y_raw <- Y_raw[keep, , drop = FALSE]
  caseid <- caseid[keep]
  Y_used <- matrix(subjectwise_center_vector(as.numeric(Y_raw), caseid), ncol = 1)
  list(Y_raw = Y_raw, Y_used = Y_used, caseid = caseid)
}

# Re-derive the fold map as run_vitaldb.R does. In the full run, check that it
# equals the fold map of the stored paper results.
get_fold_map <- function(caseid) {
  unique_cases <- sort(unique(caseid))
  set.seed(FOLD_SEED)
  case_order <- sample(unique_cases)
  fold_map <- data.frame(
    caseid = case_order,
    fold_id = rep(seq_len(K_FOLDS), length.out = length(case_order))
  ) %>% arrange(fold_id, caseid)

  write.csv(fold_map, file.path(RESULTS_DIR, "fold_map.csv"), row.names = FALSE)
  if (QUICK || !file.exists(REF_FOLD_MAP)) return(fold_map)
  ref <- read.csv(REF_FOLD_MAP)
  if (!isTRUE(all.equal(
    ref[order(ref$caseid), c("caseid", "fold_id")],
    fold_map[order(fold_map$caseid), c("caseid", "fold_id")],
    check.attributes = FALSE
  ))) {
    stop("Re-derived fold map differs from ", REF_FOLD_MAP)
  }
  ref
}

# ------------------------------------------------------------------------------
# CNN feature extractor (architecture as in run_vitaldb.R)
# ------------------------------------------------------------------------------

ppg_cnn_encoder <- nn_module(
  "ppg_cnn_encoder",
  initialize = function(emb_dim = 64, base_channels = 32, dropout = 0.10) {
    c1 <- base_channels; c2 <- 2 * base_channels; c3 <- 4 * base_channels
    self$features <- nn_sequential(
      nn_conv1d(1, c1, kernel_size = 15, stride = 2, padding = 7),
      nn_batch_norm1d(c1), nn_elu(),
      nn_conv1d(c1, c2, kernel_size = 9, stride = 2, padding = 4),
      nn_batch_norm1d(c2), nn_elu(),
      nn_conv1d(c2, c3, kernel_size = 7, stride = 2, padding = 3),
      nn_batch_norm1d(c3), nn_elu(),
      nn_conv1d(c3, c3, kernel_size = 5, stride = 1, padding = 2),
      nn_batch_norm1d(c3), nn_elu(),
      nn_adaptive_avg_pool1d(output_size = 1)
    )
    self$head <- nn_sequential(
      nn_linear(c3, emb_dim), nn_elu(), nn_dropout(p = dropout)
    )
  },
  forward = function(x) {
    if (x$dim() == 2) x <- x$unsqueeze(2)
    h <- self$features(x)$squeeze(3)
    self$head(h)
  }
)

ppg_cnn_regressor <- nn_module(
  "ppg_cnn_regressor",
  initialize = function(emb_dim = 64, base_channels = 32, hidden_dim = 64,
                        dropout = 0.10) {
    self$encoder <- ppg_cnn_encoder(emb_dim, base_channels, dropout)
    self$regression_head <- nn_sequential(
      nn_linear(emb_dim, hidden_dim), nn_elu(), nn_dropout(p = dropout),
      nn_linear(hidden_dim, 1)
    )
  },
  forward = function(x) self$regression_head(self$encoder(x)),
  encode = function(x) self$encoder(x)
)

# Same optimisation as train_ppg_feature_model() of run_vitaldb.R (Adam, lr 3e-4, wd 1e-4,
# batch 128, 100 epochs, shuffled full passes, MSE on centered CO); batches are
# indexed directly from a device tensor instead of an R dataloader for speed.
train_ppg_feature_model <- function(X_train, Y_train, device, silent = FALSE) {
  n <- nrow(X_train)
  Xt <- torch_tensor(X_train, dtype = torch_float(), device = device)
  Yt <- torch_tensor(matrix(as.numeric(Y_train), ncol = 1),
                     dtype = torch_float(), device = device)

  model <- ppg_cnn_regressor(ppg_emb_dim, cnn_base_channels, cnn_hidden_dim,
                             cnn_dropout)
  model$to(device = device)
  opt <- optim_adam(model$parameters, lr = cnn_lr, weight_decay = cnn_weight_decay)

  for (ep in seq_len(cnn_max_epochs)) {
    model$train()
    perm <- sample.int(n)
    starts <- seq.int(1, n, by = cnn_batch_size)
    total_loss <- torch_zeros(1, device = device)
    for (s in starts) {
      idx <- perm[s:min(s + cnn_batch_size - 1, n)]
      idx_t <- torch_tensor(idx, dtype = torch_long(), device = device)
      xb <- Xt$index_select(1, idx_t)
      yb <- Yt$index_select(1, idx_t)
      opt$zero_grad()
      loss <- torch_mean((model(xb) - yb)^2)
      loss$backward()
      opt$step()
      total_loss <- total_loss + loss$detach() * length(idx)
    }
    if (!silent && (ep == 1 || ep %% 10 == 0 || ep == cnn_max_epochs)) {
      cat("[PPG CNN] epoch", ep, "| train MSE:",
          round(total_loss$item() / n, 6), "|", format(Sys.time()), "\n")
    }
  }
  model
}

extract_ppg_features <- function(model, X, device, batch_size = 512) {
  model$eval()
  n <- nrow(X)
  out <- vector("list", ceiling(n / batch_size))
  ii <- 1
  with_no_grad({
    for (s in seq.int(1, n, by = batch_size)) {
      idx <- s:min(s + batch_size - 1, n)
      xb <- torch_tensor(X[idx, , drop = FALSE], dtype = torch_float(), device = device)
      out[[ii]] <- as.matrix(as_array(model$encode(xb)$cpu()))
      ii <- ii + 1
    }
  })
  do.call(rbind, out)
}

# ------------------------------------------------------------------------------
# IPP: same f-network, standardisation and prediction as invdiv(engression = TRUE)
# of the frozen invDIVcnn variant (original outcome generator, no injection).
# ------------------------------------------------------------------------------

load_invdiv_pkg <- function() {
  suppressMessages(pkgload::load_all(INVDIV_DIR, quiet = TRUE, export_all = FALSE))
  ns <- asNamespace("invDIV")
  assign("model_f", get("model_f", envir = ns), envir = globalenv())
  assign("predict.invDIV", get("predict.invDIV", envir = ns), envir = globalenv())
  invisible(TRUE)
}

# Per-environment energy-score risks for one mini-batch.
# Rows of Y_b / Y1 / Y2 are ordered env-by-env, m rows per env.
ipp_env_risks <- function(Y_b, Y1, Y2, n_env, m) {
  s1 <- (torch_norm(Y1 - Y_b, 2, dim = 2) + torch_norm(Y2 - Y_b, 2, dim = 2)) / 2
  s2 <- torch_norm(Y1 - Y2, 2, dim = 2)
  # row-wise energy score; averaging over the batch gives invDIV:::energyloss()
  r <- s1 - s2 / 2
  r$view(c(n_env, m))$mean(dim = 2)
}

# Fit IPP. Returns an object of class "invDIV" (engression form), so that
# predict.invDIV() of invDIVcnn is used unchanged for prediction.
ipp_nn <- function(X, Y, env, lambda,
                   envs_per_batch = IPP_ENVS_PER_BATCH,
                   rows_per_env = IPP_ROWS_PER_ENV,
                   num_epochs_ = num_epochs,
                   batches_per_epoch_ = batches_per_epoch,
                   lr_ = lr,
                   device = torch_device("cpu"),
                   silent = FALSE,
                   log_every = if (QUICK) 50 else 1000) {
  X <- as.matrix(X); Y <- as.matrix(Y)

  # standardisation as in invdiv(standardize = TRUE)
  muX <- apply(X, 2, mean); sddX <- pmax(apply(X, 2, stats::sd), 1e-3)
  muY <- apply(Y, 2, mean); sddY <- pmax(apply(Y, 2, stats::sd), 1e-3)
  Xs <- sweep(sweep(X, 2, muX, "-"), 2, sddX, "/")
  Ys <- sweep(sweep(Y, 2, muY, "-"), 2, sddY, "/")

  gen_f <- model_f(
    x_dim = ncol(X), h_dim = h_dim, epsy_dim = epsy_dim,
    x_emb_dim = x_emb_dim_f, hidden_dim = hidden_dim,
    out_dim = ncol(Y), num_layer = num_layer
  )
  gen_f$to(device = device)
  gen_f$train()
  opt <- optim_adam(gen_f$parameters, lr = lr_)

  Xt <- torch_tensor(Xs, dtype = torch_float(), device = device)
  Yt <- torch_tensor(Ys, dtype = torch_float(), device = device)

  env_rows <- split(seq_len(nrow(X)), env)
  n_env_total <- length(env_rows)
  E_b <- min(envs_per_batch, n_env_total)
  m <- rows_per_env
  b <- E_b * m

  n_steps <- num_epochs_ * batches_per_epoch_
  log <- list()
  acc <- c(0, 0, 0); acc_n <- 0

  for (step in seq_len(n_steps)) {
    e_sel <- sample.int(n_env_total, E_b)
    idx <- unlist(lapply(env_rows[e_sel], function(r) {
      if (length(r) >= m) r[sample.int(length(r), m)] else r[sample.int(length(r), m, replace = TRUE)]
    }), use.names = FALSE)
    idx_t <- torch_tensor(idx, dtype = torch_long(), device = device)
    X_b <- Xt$index_select(1, idx_t)
    Y_b <- Yt$index_select(1, idx_t)

    opt$zero_grad()
    Y1 <- gen_f(X_b, torch_randn(b, h_dim, device = device), torch_randn(b, epsy_dim, device = device))
    Y2 <- gen_f(X_b, torch_randn(b, h_dim, device = device), torch_randn(b, epsy_dim, device = device))

    risks <- ipp_env_risks(Y_b, Y1, Y2, E_b, m)
    mean_risk <- risks$mean()
    var_risk <- risks$var()                     # unbiased, as torch.var in ipp_nn.py
    loss <- if (lambda > 0) mean_risk + lambda * var_risk else mean_risk
    loss$backward()
    opt$step()

    if (step %% 50 == 0) {
      acc <- acc + c(loss$item(), mean_risk$item(), var_risk$item()); acc_n <- acc_n + 1
    }
    if (step %% log_every == 0) {
      rec <- acc / max(acc_n, 1)
      log[[length(log) + 1]] <- data.frame(step = step, loss = rec[1],
                                           mean_risk = rec[2], var_risk = rec[3])
      if (!silent && (step %% (10 * log_every) == 0 || step == n_steps)) {
        cat(sprintf("  [IPP lambda=%g] step %6d/%d | loss %.4f | mean R_e %.4f | Var R_e %.5f | %s\n",
                    lambda, step, n_steps, rec[1], rec[2], rec[3], format(Sys.time(), "%H:%M:%S")))
      }
      acc <- c(0, 0, 0); acc_n <- 0
    }
  }

  for (p in gen_f$parameters) p$requires_grad_(FALSE)
  gen_f$eval()
  gen_f$x_dim <- ncol(X); gen_f$h_dim <- h_dim
  gen_f$out_dim <- ncol(Y); gen_f$noise_dim <- epsy_dim

  # Same DIV_f as invdiv(engression = TRUE)
  DIV_f <- function(x, original_scale = TRUE) {
    gen_f$eval()
    x <- sweep(sweep(as.matrix(x), 2, muX, "-"), 2, sddX, "/")
    xt <- torch_tensor(x, dtype = torch_float(), device = device)
    yg <- gen_f(xt, torch_randn(nrow(x), h_dim, device = device),
                torch_randn(nrow(x), epsy_dim, device = device))
    yg <- matrix(as_array(yg$cpu()), ncol = gen_f$out_dim)
    if (original_scale) yg <- sweep(sweep(yg, 2, sddY, "*"), 2, muY, "+")
    yg
  }

  structure(list(
    DIV_f = DIV_f, gen_f = gen_f, gen_g = NULL, gen_h = NULL,
    muX = muX, sddX = sddX, muY = muY, sddY = sddY,
    standardize = TRUE, engression = TRUE, lambda = lambda,
    train_log = bind_rows(log)
  ), class = "invDIV")
}

predict_mean_quantiles <- function(object, Xtest) {
  pm <- predict.invDIV(object, Xtest, type = "mean", nsample = nsample_pred,
                       pred_batch_size = pred_batch_size, drop = FALSE)
  pq <- predict.invDIV(object, Xtest, type = "quantile", quantiles = pred_quantiles,
                       nsample = nsample_pred, pred_batch_size = pred_batch_size,
                       drop = FALSE)
  list(mean = as.numeric(pm), q10 = as.numeric(pq[, 1, 1]),
       q50 = as.numeric(pq[, 1, 2]), q90 = as.numeric(pq[, 1, 3]))
}

# Sample-based CRPS per row: E|X - y| - 0.5 E|X - X'|
crps_from_samples <- function(S, y) {
  m <- ncol(S)
  term1 <- rowMeans(abs(S - y))
  Ss <- t(apply(S, 1, sort))
  w <- (2 * seq_len(m) - m - 1) / m^2
  term2 <- 2 * as.numeric(Ss %*% w)   # E|X - X'| (V-statistic)
  term1 - 0.5 * term2
}
