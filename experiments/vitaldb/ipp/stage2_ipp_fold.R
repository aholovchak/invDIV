################################################################################
# stage2_ipp_fold.R
#
# IPP for one or more CV folds, on the stage-1 CNN features U:
#   1) lambda selection by inner leave-subjects-out validation:
#        - hold out INNER_VAL_FRAC of the fold's training subjects,
#        - fit IPP-NN for every lambda in LAMBDA_GRID on the remaining subjects,
#        - per validation subject compute the normalized CRPS
#          nCRPS = mean_t CRPS_t / sd(Y_subject)  (unsmoothed, 100 samples),
#        - criterion = mean of the worst INNER_CVAR_LEVEL share of validation
#          subjects (CVaR of subject-level nCRPS),
#        - pick lambda minimising the criterion.
#   2) refit IPP-NN on all training subjects with the chosen lambda,
#   3) predict test subjects, smooth, compute metrics exactly as for the other
#      methods; write predictions_fold_<k>.csv / metrics_fold_<k>.csv with
#      model = "IPP" in the same format as run_vitaldb.R.
#
# Usage (from the repository root):
#   Rscript experiments/vitaldb/ipp/stage2_ipp_fold.R <folds, e.g. 1 or 1,2,3> [n_threads]
#
# Seeds: inner split  BASE_SEED + 10000*fold + 4 + 7;
#        lambda j     BASE_SEED + 10000*fold + 4 + 100*j (j = position in the grid);
#        final fit    BASE_SEED + 10000*fold + 4.
################################################################################

source(file.path("experiments", "vitaldb", "ipp", "ipp_common.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: stage2_ipp_fold.R <folds> [n_threads]")
folds_to_run <- as.integer(strsplit(args[1], ",")[[1]])
n_threads <- if (length(args) > 1) as.integer(args[2]) else 2L
torch_set_num_threads(n_threads)
device <- torch_device("cpu")

load_invdiv_pkg()
write_run_info(RESULTS_DIR, list(
  K_FOLDS = K_FOLDS, FOLD_SEED = FOLD_SEED, BASE_SEED = BASE_SEED,
  lambda_grid = LAMBDA_GRID, inner_val_frac = INNER_VAL_FRAC,
  inner_cvar_level = INNER_CVAR_LEVEL, num_layer = num_layer, num_epochs = num_epochs,
  batches_per_epoch = batches_per_epoch, envs_per_batch = IPP_ENVS_PER_BATCH,
  rows_per_env = IPP_ROWS_PER_ENV, cnn_max_epochs = cnn_max_epochs,
  data = normalizePath(DATA_DIR)))

for (fold_id in folds_to_run) {

fold_pred_file <- file.path(RESULTS_DIR, paste0("predictions_fold_", fold_id, ".csv"))
fold_metric_file <- file.path(RESULTS_DIR, paste0("metrics_fold_", fold_id, ".csv"))
lambda_file <- file.path(RESULTS_DIR, paste0("lambda_selection_fold_", fold_id, ".csv"))
trainlog_file <- file.path(RESULTS_DIR, paste0("train_log_fold_", fold_id, ".csv"))

if (file.exists(fold_pred_file) && file.exists(fold_metric_file)) {
  cat("[SKIP] fold", fold_id, "already done\n"); next
}

feat_file <- file.path(FEATURE_DIR, paste0("features_fold_", fold_id, ".rds"))
while (!file.exists(feat_file)) {
  cat("waiting for", feat_file, "\n")
  Sys.sleep(60)   # wait for stage 1
}
Sys.sleep(5)
feat <- readRDS(feat_file)

tg <- load_targets()
caseid <- tg$caseid
idx_train <- feat$idx_train
idx_test <- feat$idx_test
U_train <- feat$U_train
U_test <- feat$U_test
Y_train <- tg$Y_used[idx_train, , drop = FALSE]
Y_test <- tg$Y_used[idx_test, , drop = FALSE]
caseid_train <- caseid[idx_train]
caseid_test <- caseid[idx_test]

cat("Fold", fold_id, "| train subjects", length(unique(caseid_train)),
    "| test subjects", length(unique(caseid_test)), "|", format(Sys.time()), "\n")

seed_fold <- BASE_SEED + 10000 * fold_id + IPP_METHOD_INDEX

# ------------------------------------------------------------------------------
# 1) lambda selection (inner leave-subjects-out validation)
# ------------------------------------------------------------------------------

if (file.exists(lambda_file)) {
  lam_tab <- read.csv(lambda_file)
} else {
  train_cases <- sort(unique(caseid_train))
  set.seed(seed_fold + 7)
  val_cases <- sort(sample(train_cases, round(INNER_VAL_FRAC * length(train_cases))))
  in_fit <- !(caseid_train %in% val_cases)
  in_val <- caseid_train %in% val_cases

  lam_rows <- list()
  for (j in seq_along(LAMBDA_GRID)) {
    lam <- LAMBDA_GRID[j]
    cat("\n[inner] lambda =", lam, "|", format(Sys.time()), "\n")
    set_all_seeds(seed_fold + 100 * j)
    fit <- ipp_nn(U_train[in_fit, , drop = FALSE], Y_train[in_fit, , drop = FALSE],
                  env = caseid_train[in_fit], lambda = lam, device = device)

    S <- predict.invDIV(fit, U_train[in_val, , drop = FALSE], type = "sample",
                        nsample = nsample_pred, pred_batch_size = pred_batch_size,
                        drop = FALSE)[, 1, ]
    yv <- as.numeric(Y_train[in_val, 1])
    crps <- crps_from_samples(S, yv)
    mse_row <- (rowMeans(S) - yv)^2
    cv <- caseid_train[in_val]
    subj <- data.frame(caseid = cv, crps = crps, se = mse_row, y = yv) %>%
      group_by(caseid) %>%
      summarise(ncrps = mean(crps) / sd(y), nmse = mean(se) / var(y), .groups = "drop")
    k_tail <- max(1L, ceiling((1 - INNER_CVAR_LEVEL) * nrow(subj)))
    worst <- sort(subj$ncrps, decreasing = TRUE)[seq_len(k_tail)]
    tl <- tail(fit$train_log, 5)
    lam_rows[[j]] <- data.frame(
      fold_id = fold_id, lambda = lam,
      n_fit_subjects = length(unique(caseid_train[in_fit])),
      n_val_subjects = nrow(subj),
      val_ncrps_mean = mean(subj$ncrps),
      val_ncrps_cvar = mean(worst),
      val_nmse_mean = mean(subj$nmse),
      val_ncrps_sd_across_subjects = sd(subj$ncrps),
      train_mean_risk_end = mean(tl$mean_risk),
      train_var_risk_end = mean(tl$var_risk)
    )
    print(lam_rows[[j]])
    rm(fit, S); gc()
  }
  lam_tab <- bind_rows(lam_rows)
  lam_tab$selected <- lam_tab$lambda == lam_tab$lambda[which.min(lam_tab$val_ncrps_cvar)]
  write.csv(lam_tab, lambda_file, row.names = FALSE)
}

lambda_star <- lam_tab$lambda[which(lam_tab$selected)[1]]
cat("\n[selected] lambda* =", lambda_star, "for fold", fold_id, "\n")

# ------------------------------------------------------------------------------
# 2) final fit on all training subjects
# ------------------------------------------------------------------------------

set_all_seeds(seed_fold)
fit <- ipp_nn(U_train, Y_train, env = caseid_train, lambda = lambda_star, device = device)
write.csv(cbind(fold_id = fold_id, lambda = lambda_star, fit$train_log),
          trainlog_file, row.names = FALSE)

# ------------------------------------------------------------------------------
# 3) predictions + metrics, same format as run_vitaldb.R
# ------------------------------------------------------------------------------

pred_out <- predict_mean_quantiles(fit, U_test)

sm <- function(v) smooth_by_subject(v, caseid_test, win = EMA_WIN)
Y_test_smooth <- sm(as.numeric(Y_test))

pred_df <- data.frame(
  fold_id = fold_id,
  caseid = caseid_test,
  row_index = idx_test,
  segment_index = ave(idx_test, caseid_test, FUN = seq_along),
  model = "IPP",
  norm = NORM_TAG,
  center = CENTER,
  feature_space = TRUE,
  feature_dim = ppg_emb_dim,
  target_preprocessing = TARGET_PREP,
  Y_true_raw_unmodified = as.numeric(tg$Y_raw[idx_test, 1]),
  Y_true_model_used = as.numeric(Y_test),
  Y_true_smooth_used = Y_test_smooth,
  Y_pred_mean_raw = pred_out$mean,
  Y_pred_q10_raw = pred_out$q10,
  Y_pred_q50_raw = pred_out$q50,
  Y_pred_q90_raw = pred_out$q90,
  Y_pred_mean_smooth = sm(pred_out$mean),
  Y_pred_q10_smooth = sm(pred_out$q10),
  Y_pred_q50_smooth = sm(pred_out$q50),
  Y_pred_q90_smooth = sm(pred_out$q90)
)

metric_df <- compute_subject_metric(
  y_true_smooth = pred_df$Y_true_smooth_used,
  y_pred_mean_smooth = pred_df$Y_pred_mean_smooth,
  y_pred_q10_smooth = pred_df$Y_pred_q10_smooth,
  y_pred_q50_smooth = pred_df$Y_pred_q50_smooth,
  y_pred_q90_smooth = pred_df$Y_pred_q90_smooth,
  caseid = pred_df$caseid,
  model_name = "IPP",
  norm_tag = NORM_TAG
)
metric_df$fold_id <- fold_id
metric_df$feature_space <- TRUE
metric_df$feature_dim <- ppg_emb_dim
metric_df$target_preprocessing <- TARGET_PREP

write.csv(pred_df, fold_pred_file, row.names = FALSE)
write.csv(metric_df, fold_metric_file, row.names = FALSE)
cat("[SAVED]", fold_pred_file, "\n[SAVED]", fold_metric_file, "\n")
cat("Fold", fold_id, "| lambda*", lambda_star,
    "| median nMSE", round(median(metric_df$nmse, na.rm = TRUE), 3),
    "| mean nMSE", round(mean(metric_df$nmse, na.rm = TRUE), 3),
    "|", format(Sys.time()), "\n")
}  # folds
cat("Stage 2 done.\n")
