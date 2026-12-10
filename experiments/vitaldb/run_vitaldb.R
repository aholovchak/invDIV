################################################################################
# VitalDB: cardiac output (CO) from raw PPG, subject-wise K-fold cross-validation.
#
# Run from the repository root:
#   Rscript experiments/vitaldb/run_vitaldb.R
#   INVDIV_QUICK=1 Rscript experiments/vitaldb/run_vitaldb.R        # quick check
#
# Data. Three .npy files in INVDIV_DATA (default data/vitaldb), see data/README.md:
#   X_papagei_PPG.npy (n x 1250), Y_papagei_COraw.npy (n x 1), caseid_papagei_raw.npy (n).
# Each subject (caseid) is one environment. Z is the one-hot subject indicator.
#
# Pipeline, inside each fold (test subjects are never used for fitting):
#   1. Centre X and Y per subject (one scalar mean per subject for X, one for Y).
#   2. Fit a 1D-CNN regression of Y on raw PPG on the training subjects.
#      Its 64-dimensional penultimate layer U = E(X_raw) is used as X below.
#   3. Fit the methods on (U, Z, Y):
#        invDIV      invDIV (frozen variant experiments/vitaldb/invDIVcnn), alpha = ALPHA,
#                    post-additive outcome generator f(x, v, e) = f1(x) + f2(v, e)
#                    (pa_inject.R) and noise annealing of h (anneal_inject.R);
#        DIV         DistributionIV (baselines/DistributionIV_CNN);
#        engression  invDIV package with engression = TRUE (original generator).
#   4. For the test subjects, estimate the mean and the 0.1, 0.5, 0.9 quantiles of
#      the conditional distribution of Y given U from 100 Monte Carlo samples.
#   5. Smooth Y and the predictions per subject (causal EMA, window 16), then
#      compute per-subject MSE, nMSE = MSE / Var(Y) and pinball losses
#      (normalised by sd(Y)).
#
# Environment variables (besides those of experiments/common/setup.R):
#   METHODS    comma list of DIV, engression, invDIV        (default invDIV)
#   FOLDS      comma list of folds to run                    (default all)
#   K_FOLDS    number of folds                               (default 10; quick 3)
#   ALPHA      invDIV alpha                                  (default 0.05)
#   EPSH_DIM   dimension of the noise of h in invDIV         (default 10)
#   GENERATOR  pa | standard: outcome generator of invDIV    (default pa)
#   ANNEAL     1 | 0: anneal the noise of h in invDIV        (default 1)
#   ANNEAL_FRAC fraction of epochs after which h is deterministic (default 0.5)
#
# Output: <INVDIV_OUTPUT>/vitaldb/invdiv/ for invDIV and
#         <INVDIV_OUTPUT>/vitaldb/div_engression/ for DIV and engression.
# Per fold: metrics_fold_<k>.csv (one row per test subject and method) and
# predictions_fold_<k>.csv (one row per segment; stays local, never in results/).
# Folds already present are skipped, so several processes can share the folds.
# After the loop: all_subject_metrics.csv, summary_metrics.csv, run_info.txt.
################################################################################

source(file.path("experiments", "common", "setup.R"))

suppressPackageStartupMessages({
  library(RcppCNPy)
  library(dplyr)
  library(coro)
})

env_or <- function(name, default) {
  v <- Sys.getenv(name, unset = "")
  if (nzchar(v)) v else default
}

################################################################################
# Settings (paper values; quick mode overrides marked)
################################################################################

METHODS <- strsplit(env_or("METHODS", "invDIV"), ",")[[1]]
stopifnot(all(METHODS %in% c("DIV", "engression", "invDIV")))

CENTER <- TRUE
K_FOLDS <- as.integer(env_or("K_FOLDS", if (QUICK) "3" else "10"))
FOLD_SEED <- 2026L
BASE_SEED <- 1
NORM_TAG <- "ppgCNNfeatures_subjectCenterX_centerY"
TARGET_PREP <- "center_first_smooth_for_metrics"

ALPHA <- as.numeric(env_or("ALPHA", "0.05"))
GENERATOR <- env_or("GENERATOR", "pa")
ANNEAL <- env_or("ANNEAL", "1") == "1"

EMA_WIN <- 16

ppg_emb_dim <- 64              # dimension of U = E(X_raw)
epsx_dim <- 10
epsh_dim <- 10
epsy_dim <- 10
epsh_dim_invdiv <- as.integer(env_or("EPSH_DIM", "10"))
h_dim <- 32
z_emb_dim_g <- 16
z_emb_dim_h <- 16
x_emb_dim_h <- ppg_emb_dim
x_emb_dim_f <- ppg_emb_dim
hidden_dim <- 64
# Number of layers: 3 for all methods, as in the cluster version of the script
# that produced the DIV and engression results (cv10_ppgraw_center2) and in the
# invDIV paper run (cv10_ppgraw_center2_pa_anneal_alpha0.05).
num_layer_invdiv <- 3
num_layer_baselines <- 3

batch_size <- 256
batches_per_epoch <- 5
drop_last <- FALSE
lr <- 1e-3
num_epochs <- as.integer(env_or("NUM_EPOCHS", if (QUICK) "20" else "10000"))

cnn_batch_size <- 128
cnn_max_epochs <- as.integer(env_or("CNN_MAX_EPOCHS", if (QUICK) "2" else "100"))
cnn_lr <- 3e-4
cnn_weight_decay <- 1e-4
cnn_base_channels <- 32
cnn_hidden_dim <- 64
cnn_dropout <- 0.10

nsample_pred <- 100
pred_batch_size <- 2048
pred_quantiles <- c(0.1, 0.5, 0.9)

standardize <- TRUE
standardize_Z <- FALSE

# Quick mode: the first QUICK_SUBJECTS subjects (sorted caseid) only.
QUICK_SUBJECTS <- as.integer(env_or("QUICK_SUBJECTS", "12"))

method_dir <- function(method) {
  out_dir("vitaldb", if (method == "invDIV") "invdiv" else "div_engression")
}

################################################################################
# Packages: frozen invDIV variant (+ run-time injection) and DIV baseline
################################################################################

suppressMessages(pkgload::load_all(file.path("experiments", "vitaldb", "invDIVcnn"),
                                   quiet = TRUE, export_all = FALSE))
ns_inv <- asNamespace("invDIV")
swap_names <- c("model_f", "model_h", "train_gen_hf")
original_code <- mget(swap_names, envir = ns_inv)
if (GENERATOR == "pa") source(file.path("experiments", "vitaldb", "pa_inject.R"))
if (ANNEAL) source(file.path("experiments", "vitaldb", "anneal_inject.R"))
modified_code <- mget(swap_names, envir = ns_inv)

# invDIV uses the modified generator; engression uses the original package code,
# as in the run that produced the stored engression results.
use_code <- function(code) {
  for (nm in names(code)) {
    if (bindingIsLocked(nm, ns_inv)) unlockBinding(nm, ns_inv)
    assign(nm, code[[nm]], envir = ns_inv)
  }
}

load_div("CNN")
invdiv_fun <- get("invdiv", envir = ns_inv)
div_fun <- get("div", envir = asNamespace("DistributionIV"))

# Device of the CNN feature extractor. The invDIVcnn and DistributionIV_CNN
# packages choose their own device: cuda if available, else cpu.
get_cnn_device <- function() {
  d <- Sys.getenv("INVDIV_DEVICE")
  if (nzchar(d)) return(torch_device(d))
  if (cuda_is_available()) torch_device("cuda") else torch_device("cpu")
}

################################################################################
# Helpers
################################################################################

set_all_seeds <- function(seed) {
  set.seed(seed)
  torch_manual_seed(seed)
}

safe_cuda_empty_cache <- function() {
  if (cuda_is_available()) try(cuda_empty_cache(), silent = TRUE)
}

# Causal exponential moving average, used only before computing the metrics.
ema_causal_1d <- function(x, win = 16) {
  x <- as.numeric(x)
  if (win <= 1 || length(x) == 0) return(x)
  a <- 2 / (win + 1)
  y <- numeric(length(x))
  y[1] <- x[1]
  if (length(x) > 1) for (i in 2:length(x)) y[i] <- a * x[i] + (1 - a) * y[i - 1]
  y
}

smooth_by_subject <- function(y, subject_id, win = 16) {
  y <- as.numeric(y)
  out <- numeric(length(y))
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    out[idx] <- ema_causal_1d(y[idx], win = win)
  }
  out
}

subjectwise_center_vector <- function(y, subject_id) {
  y <- as.numeric(y)
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    y[idx] <- y[idx] - mean(y[idx], na.rm = TRUE)
  }
  y
}

# One scalar mean per subject (over all segments and time points).
subjectwise_center_matrix_allvalues <- function(M, subject_id) {
  M <- as.matrix(M)
  for (sid in unique(subject_id)) {
    idx <- which(subject_id == sid)
    M[idx, ] <- M[idx, , drop = FALSE] - mean(M[idx, , drop = FALSE], na.rm = TRUE)
  }
  M
}

pinball_loss_v <- function(y, q, tau) {
  u <- as.numeric(y) - as.numeric(q)
  mean(pmax(tau * u, (tau - 1) * u), na.rm = TRUE)
}

compute_subject_metric <- function(y_true_smooth, y_pred_mean_smooth,
                                   y_pred_q10_smooth, y_pred_q50_smooth,
                                   y_pred_q90_smooth, caseid, model_name, norm_tag) {
  out <- lapply(sort(unique(caseid)), function(cid) {
    idx <- which(caseid == cid)
    yt <- as.numeric(y_true_smooth[idx])
    yp <- as.numeric(y_pred_mean_smooth[idx])
    mse <- mean((yt - yp)^2, na.rm = TRUE)
    var_y <- var(yt, na.rm = TRUE)
    sd_y <- sd(yt, na.rm = TRUE)
    nmse <- if (is.na(var_y) || var_y <= 0) NA_real_ else mse / var_y
    p10 <- pinball_loss_v(yt, y_pred_q10_smooth[idx], 0.10)
    p50 <- pinball_loss_v(yt, y_pred_q50_smooth[idx], 0.50)
    p90 <- pinball_loss_v(yt, y_pred_q90_smooth[idx], 0.90)
    nz <- function(p) if (is.na(sd_y) || sd_y <= 0) NA_real_ else p / sd_y
    data.frame(
      caseid = cid, model = model_name, norm = norm_tag, n = length(idx),
      mse = mse, var_y = var_y, sd_y = sd_y, nmse = nmse,
      pinball_10 = p10, pinball_50 = p50, pinball_90 = p90,
      pinball_mean = mean(c(p10, p50, p90), na.rm = TRUE),
      npinball_10 = nz(p10), npinball_50 = nz(p50), npinball_90 = nz(p90),
      npinball_mean = mean(c(nz(p10), nz(p50), nz(p90)), na.rm = TRUE)
    )
  })
  bind_rows(out)
}

make_Z_train <- function(caseid_train) {
  lev <- sort(unique(caseid_train))
  Z <- model.matrix(~ factor(caseid_train, levels = lev) - 1)
  colnames(Z) <- paste0("case_", lev)
  Z
}

extract_quantile_columns <- function(pq) {
  d <- dim(pq)
  if (length(d) == 3) return(list(q10 = pq[, 1, 1], q50 = pq[, 1, 2], q90 = pq[, 1, 3]))
  if (length(d) == 2 && ncol(pq) == 3) return(list(q10 = pq[, 1], q50 = pq[, 2], q90 = pq[, 3]))
  stop("Unexpected shape of quantile prediction output: ", paste(d, collapse = " x "))
}

predict_mean_quantiles <- function(object, Xtest) {
  pm <- predict(object, Xtest = Xtest, type = "mean", nsample = nsample_pred,
                pred_batch_size = pred_batch_size, drop = FALSE)
  pq <- predict(object, Xtest = Xtest, type = "quantile", quantiles = pred_quantiles,
                nsample = nsample_pred, pred_batch_size = pred_batch_size, drop = FALSE)
  q <- extract_quantile_columns(pq)
  list(mean = as.numeric(pm), q10 = as.numeric(q$q10),
       q50 = as.numeric(q$q50), q90 = as.numeric(q$q90))
}

################################################################################
# CNN feature extractor: raw PPG -> U (64-dim)
################################################################################

ppg_dataset <- dataset(
  name = "ppg_dataset",
  initialize = function(X, Y) {
    self$X <- torch_tensor(as.matrix(X), dtype = torch_float())
    self$Y <- torch_tensor(matrix(as.numeric(Y), ncol = 1), dtype = torch_float())
    self$n <- nrow(X)
  },
  .getitem = function(i) list(x = self$X[i, ], y = self$Y[i, ]),
  .length = function() self$n
)

ppg_x_dataset <- dataset(
  name = "ppg_x_dataset",
  initialize = function(X) {
    self$X <- torch_tensor(as.matrix(X), dtype = torch_float())
    self$n <- nrow(X)
  },
  .getitem = function(i) self$X[i, ],
  .length = function() self$n
)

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
    self$head <- nn_sequential(nn_linear(c3, emb_dim), nn_elu(), nn_dropout(p = dropout))
  },
  forward = function(x) {
    if (x$dim() == 2) x <- x$unsqueeze(2)   # [batch, L] -> [batch, 1, L]
    self$head(self$features(x)$squeeze(3))
  }
)

ppg_cnn_regressor <- nn_module(
  "ppg_cnn_regressor",
  initialize = function(emb_dim = 64, base_channels = 32, hidden_dim = 64, dropout = 0.10) {
    self$encoder <- ppg_cnn_encoder(emb_dim, base_channels, dropout)
    self$regression_head <- nn_sequential(
      nn_linear(emb_dim, hidden_dim), nn_elu(), nn_dropout(p = dropout),
      nn_linear(hidden_dim, 1)
    )
  },
  forward = function(x) self$regression_head(self$encoder(x)),
  encode = function(x) self$encoder(x)
)

# Least-squares fit of the conditional mean of Y given X_raw (Adam).
train_ppg_feature_model <- function(X_train, Y_train, device) {
  dl <- dataloader(ppg_dataset(X_train, Y_train), batch_size = cnn_batch_size,
                   shuffle = TRUE, drop_last = FALSE)
  model <- ppg_cnn_regressor(ppg_emb_dim, cnn_base_channels, cnn_hidden_dim, cnn_dropout)
  model$to(device = device)
  opt <- optim_adam(model$parameters, lr = cnn_lr, weight_decay = cnn_weight_decay)
  for (ep in seq_len(cnn_max_epochs)) {
    model$train()
    total <- 0; n_tot <- 0
    coro::loop(for (b in dl) {
      xb <- b$x$to(device = device); yb <- b$y$to(device = device)
      opt$zero_grad()
      loss <- torch_mean((model(xb) - yb)^2)
      loss$backward()
      opt$step()
      total <- total + loss$item() * xb$size(1); n_tot <- n_tot + xb$size(1)
    })
    if (ep == 1 || ep %% 10 == 0 || ep == cnn_max_epochs)
      cat("[PPG CNN] epoch", ep, "| train MSE:", round(total / max(n_tot, 1), 6), "\n")
  }
  model
}

extract_ppg_features <- function(model, X, device, batch_size = 512) {
  dl <- dataloader(ppg_x_dataset(X), batch_size = batch_size, shuffle = FALSE)
  model$eval(); model$to(device = device)
  out <- list()
  with_no_grad({
    coro::loop(for (xb in dl) {
      out[[length(out) + 1]] <- as.matrix(as_array(model$encode(xb$to(device = device))$cpu()))
    })
  })
  do.call(rbind, out)
}

################################################################################
# Fit one method on (U, Z, Y) and predict the test subjects
################################################################################

fit_predict_one_method <- function(method, X_train, Y_train, Z_train, X_test, seed) {
  set_all_seeds(seed)
  if (method == "DIV") {
    mod <- div_fun(
      X = X_train, Z = Z_train, Y = Y_train, W = NULL,
      epsx_dim = epsx_dim, epsh_dim = epsh_dim, epsy_dim = epsy_dim,
      z_emb_dim_g = z_emb_dim_g, x_emb_dim_f = x_emb_dim_f,
      z_encoder_type_g = "lookup", x_encoder_type_f = "none", g_model_type = "mlp",
      hidden_dim = hidden_dim, num_epochs = num_epochs, batch_size = batch_size,
      batches_per_epoch = batches_per_epoch, drop_last = drop_last,
      num_layer = num_layer_baselines, lr = lr, beta = 1,
      standardize = standardize, standardize_Z = standardize_Z, silent = FALSE
    )
  } else {
    is_eng <- method == "engression"
    use_code(if (is_eng) original_code else modified_code)
    mod <- invdiv_fun(
      X = X_train, Z = Z_train, Y = Y_train,
      epsx_dim = epsx_dim, epsh_dim = if (is_eng) epsh_dim else epsh_dim_invdiv,
      epsy_dim = epsy_dim, h_dim = h_dim,
      z_encoder_type_g = "lookup", z_encoder_type_h = "lookup",
      x_encoder_type_h = "none", x_encoder_type_f = "none",
      z_emb_dim_g = z_emb_dim_g, z_emb_dim_h = z_emb_dim_h,
      x_emb_dim_h = x_emb_dim_h, x_emb_dim_f = x_emb_dim_f,
      hidden_dim = hidden_dim, alpha = if (is_eng) 1 else ALPHA,
      num_epochs = num_epochs, batch_size = batch_size,
      batches_per_epoch = batches_per_epoch, drop_last = drop_last,
      num_layer = if (is_eng) num_layer_baselines else num_layer_invdiv, lr = lr,
      standardize = standardize, standardize_Z = standardize_Z,
      engression = is_eng, silent = FALSE
    )
  }
  out <- predict_mean_quantiles(mod, X_test)
  rm(mod); gc(); safe_cuda_empty_cache()
  out
}

################################################################################
# Data
################################################################################

files <- file.path(DATA_ROOT, c("X_papagei_PPG.npy", "Y_papagei_COraw.npy",
                                 "caseid_papagei_raw.npy"))
missing <- files[!file.exists(files)]
if (length(missing) > 0)
  stop("Missing data file(s): ", paste(missing, collapse = ", "),
       "\nSee data/README.md, or set INVDIV_DATA.", call. = FALSE)

X_raw <- npyLoad(files[1])
Y_raw <- npyLoad(files[2])
if (is.null(dim(Y_raw))) Y_raw <- matrix(Y_raw, ncol = 1)
caseid <- as.integer(npyLoad(files[3]))

if (QUICK) {
  keep <- caseid %in% sort(unique(caseid))[seq_len(QUICK_SUBJECTS)]
  X_raw <- X_raw[keep, , drop = FALSE]
  Y_raw <- Y_raw[keep, , drop = FALSE]
  caseid <- caseid[keep]
}

# Centre first; smoothing is used only for the metrics.
X_used <- subjectwise_center_matrix_allvalues(X_raw, caseid)
Y_used <- matrix(subjectwise_center_vector(Y_raw, caseid), ncol = 1)
rm(X_raw); gc()

unique_cases <- sort(unique(caseid))
cat("Rows:", nrow(X_used), "| segment length:", ncol(X_used),
    "| subjects:", length(unique_cases), "| quick:", QUICK, "\n")

################################################################################
# Subject-level folds (same seed and rule as the paper run)
################################################################################

if (K_FOLDS < 2 || K_FOLDS > length(unique_cases)) stop("Invalid K_FOLDS.")
set.seed(FOLD_SEED)
case_order <- sample(unique_cases)
fold_map <- data.frame(caseid = case_order,
                       fold_id = rep(seq_len(K_FOLDS), length.out = length(case_order))) %>%
  arrange(fold_id, caseid)
folds <- split(fold_map$caseid, fold_map$fold_id)

groups <- unique(vapply(METHODS, method_dir, ""))
for (d in groups) write.csv(fold_map, file.path(d, "fold_map.csv"), row.names = FALSE)

settings <- list(
  methods = METHODS, K_FOLDS = K_FOLDS, FOLD_SEED = FOLD_SEED, BASE_SEED = BASE_SEED,
  ALPHA = ALPHA, GENERATOR = GENERATOR, ANNEAL = ANNEAL,
  ANNEAL_FRAC = env_or("ANNEAL_FRAC", "0.5"), epsh_dim_invdiv = epsh_dim_invdiv,
  num_layer_invdiv = num_layer_invdiv, num_layer_baselines = num_layer_baselines,
  num_epochs = num_epochs, batches_per_epoch = batches_per_epoch, batch_size = batch_size,
  cnn_max_epochs = cnn_max_epochs, nsample_pred = nsample_pred, EMA_WIN = EMA_WIN,
  n_subjects = length(unique_cases), data = normalizePath(DATA_ROOT),
  seeds = "CNN: BASE_SEED + 50000*fold; method: BASE_SEED + 10000*fold + (DIV 1, engression 2, invDIV 3)"
)
for (d in groups) write_run_info(d, settings)

################################################################################
# Cross-validation loop
################################################################################

FOLDS_RUN <- if (nzchar(Sys.getenv("FOLDS")))
  as.integer(strsplit(Sys.getenv("FOLDS"), ",")[[1]]) else seq_len(K_FOLDS)

fold_files <- function(method, fold_id) {
  d <- method_dir(method)
  list(pred = file.path(d, paste0("predictions_fold_", fold_id, ".csv")),
       metric = file.path(d, paste0("metrics_fold_", fold_id, ".csv")))
}

method_done <- function(method, fold_id) {
  f <- fold_files(method, fold_id)
  file.exists(f$pred) && file.exists(f$metric) && method %in% read.csv(f$metric)$model
}

# Append rows of one method to a fold file (rows of the same method are replaced).
append_rows <- function(file, df, method) {
  if (file.exists(file)) {
    old <- read.csv(file)
    df <- bind_rows(old[old$model != method, , drop = FALSE], df)
  }
  write.csv(df, file, row.names = FALSE)
}

for (fold_id in FOLDS_RUN) {
  todo <- METHODS[!vapply(METHODS, method_done, TRUE, fold_id = fold_id)]
  if (length(todo) == 0) {
    cat("[SKIP] fold", fold_id, "already done for", paste(METHODS, collapse = ", "), "\n")
    next
  }
  test_cases <- folds[[as.character(fold_id)]]
  cat("\n==== Fold", fold_id, "/", K_FOLDS, "| held-out subjects:",
      paste(test_cases, collapse = ", "), "====\n")

  idx_test <- which(caseid %in% test_cases)
  idx_train <- which(!caseid %in% test_cases)
  Y_train <- Y_used[idx_train, , drop = FALSE]
  Y_test <- Y_used[idx_test, , drop = FALSE]
  caseid_test <- caseid[idx_test]
  Z_train <- make_Z_train(caseid[idx_train])

  # Fold-wise CNN features.
  set_all_seeds(BASE_SEED + 50000 * fold_id)
  device_cnn <- get_cnn_device()
  cnn <- train_ppg_feature_model(X_used[idx_train, , drop = FALSE], Y_train, device_cnn)
  U_train <- extract_ppg_features(cnn, X_used[idx_train, , drop = FALSE], device_cnn)
  U_test <- extract_ppg_features(cnn, X_used[idx_test, , drop = FALSE], device_cnn)
  rm(cnn); gc(); safe_cuda_empty_cache()

  Y_test_smooth <- smooth_by_subject(Y_test, caseid_test, EMA_WIN)
  sm <- function(v) smooth_by_subject(v, caseid_test, EMA_WIN)

  for (method in todo) {
    cat("\n[START]", method, "| fold", fold_id, "|", format(Sys.time()), "\n")
    seed <- BASE_SEED + 10000 * fold_id + match(method, c("DIV", "engression", "invDIV"))
    p <- fit_predict_one_method(method, U_train, Y_train, Z_train, U_test, seed)

    pred_df <- data.frame(
      fold_id = fold_id, caseid = caseid_test, row_index = idx_test,
      segment_index = ave(idx_test, caseid_test, FUN = seq_along),
      model = method, norm = NORM_TAG, center = CENTER, feature_space = TRUE,
      feature_dim = ppg_emb_dim, target_preprocessing = TARGET_PREP,
      Y_true_raw_unmodified = as.numeric(Y_raw[idx_test, 1]),
      Y_true_model_used = as.numeric(Y_test),
      Y_true_smooth_used = Y_test_smooth,
      Y_pred_mean_raw = p$mean, Y_pred_q10_raw = p$q10,
      Y_pred_q50_raw = p$q50, Y_pred_q90_raw = p$q90,
      Y_pred_mean_smooth = sm(p$mean), Y_pred_q10_smooth = sm(p$q10),
      Y_pred_q50_smooth = sm(p$q50), Y_pred_q90_smooth = sm(p$q90)
    )
    metric_df <- compute_subject_metric(
      pred_df$Y_true_smooth_used, pred_df$Y_pred_mean_smooth,
      pred_df$Y_pred_q10_smooth, pred_df$Y_pred_q50_smooth, pred_df$Y_pred_q90_smooth,
      pred_df$caseid, method, NORM_TAG
    )
    metric_df$fold_id <- fold_id
    metric_df$feature_space <- TRUE
    metric_df$feature_dim <- ppg_emb_dim
    metric_df$target_preprocessing <- TARGET_PREP

    f <- fold_files(method, fold_id)
    append_rows(f$pred, pred_df, method)
    append_rows(f$metric, metric_df, method)
    cat("[DONE]", method, "| fold", fold_id, "| median nMSE",
        round(median(metric_df$nmse, na.rm = TRUE), 3), "|", format(Sys.time()), "\n")
  }
  rm(U_train, U_test); gc(); safe_cuda_empty_cache()
}

################################################################################
# Aggregate all available folds
################################################################################

summarise_metric <- function(df, v) {
  x <- df[[v]]
  setNames(data.frame(mean(x, na.rm = TRUE), median(x, na.rm = TRUE),
                      quantile(x, 0.25, na.rm = TRUE), quantile(x, 0.75, na.rm = TRUE)),
           paste0(c("mean_", "median_", "q25_", "q75_"), sub("_mean$", "", v)))
}

for (d in groups) {
  mf <- list.files(d, pattern = "^metrics_fold_.*\\.csv$", full.names = TRUE)
  pf <- list.files(d, pattern = "^predictions_fold_.*\\.csv$", full.names = TRUE)
  if (length(mf) == 0) next
  all_m <- bind_rows(lapply(mf, read.csv))
  write.csv(all_m, file.path(d, "all_subject_metrics.csv"), row.names = FALSE)
  write.csv(bind_rows(lapply(pf, read.csv)), file.path(d, "all_row_predictions.csv"),
            row.names = FALSE)
  vars <- c("mse", "nmse", "pinball_10", "pinball_50", "pinball_90", "pinball_mean",
            "npinball_10", "npinball_50", "npinball_90", "npinball_mean")
  summ <- all_m %>%
    group_by(model, norm, target_preprocessing, feature_space, feature_dim) %>%
    group_modify(~ bind_cols(data.frame(n_subjects = nrow(.x)),
                             lapply(vars, function(v) summarise_metric(.x, v)))) %>%
    ungroup()
  write.csv(summ, file.path(d, "summary_metrics.csv"), row.names = FALSE)
  cat("Aggregated", length(mf), "fold file(s) in", d, "\n")
}
cat("Done.\n")
