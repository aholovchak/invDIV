################################################################################
# stage1_cnn_features.R
#
# For each CV fold: fit the fold-wise PPG CNN feature extractor as in
# run_vitaldb.R (same architecture, optimiser, epochs, seed formula) on the
# training subjects and save U_train / U_test to
#   <INVDIV_OUTPUT>/vitaldb/ipp/cnn_features/features_fold_<k>.rds
# (per-row features of VitalDB data: keep them local, never in results/).
#
# The features differ from those of the other methods: the batches are drawn by
# a different loop, and the paper run used MPS (Apple GPU) here and CUDA there.
#
# Usage (from the repository root):
#   Rscript experiments/vitaldb/ipp/stage1_cnn_features.R [folds, e.g. 1,2,3]
################################################################################

source(file.path("experiments", "vitaldb", "ipp", "ipp_common.R"))

args <- commandArgs(trailingOnly = TRUE)
folds_to_run <- if (length(args) > 0) as.integer(strsplit(args[1], ",")[[1]]) else seq_len(K_FOLDS)

# Device: INVDIV_DEVICE if set, else mps (as in the paper run), cuda, cpu.
device <- if (nzchar(Sys.getenv("INVDIV_DEVICE"))) torch_device(Sys.getenv("INVDIV_DEVICE")) else
  if (backends_mps_is_available()) torch_device("mps") else
  if (cuda_is_available()) torch_device("cuda") else torch_device("cpu")
cat("CNN device:", device$type, "\n")

tg <- load_targets()
caseid <- tg$caseid
fold_map <- get_fold_map(caseid)
cat("Fold map ready (checked against", REF_FOLD_MAP, "in the full run)\n")

cat("Loading raw PPG ...\n")
X_raw <- npyLoad(file.path(DATA_DIR, "X_papagei_PPG.npy"))
X_raw <- X_raw[rows_used(as.integer(npyLoad(file.path(DATA_DIR, "caseid_papagei_raw.npy")))), , drop = FALSE]
X_used <- subjectwise_center_matrix_allvalues(X_raw, caseid)
rm(X_raw); gc()
cat("X dim:", paste(dim(X_used), collapse = " x "), "\n")

for (fold_id in folds_to_run) {
  out_file <- file.path(FEATURE_DIR, paste0("features_fold_", fold_id, ".rds"))
  if (file.exists(out_file)) {
    cat("[SKIP] features exist for fold", fold_id, "\n")
    next
  }
  test_cases <- fold_map$caseid[fold_map$fold_id == fold_id]
  idx_test <- which(caseid %in% test_cases)
  idx_train <- which(!caseid %in% test_cases)

  cat("\n=== Fold", fold_id, "| train rows", length(idx_train),
      "| test rows", length(idx_test), "|", format(Sys.time()), "===\n")

  set_all_seeds(BASE_SEED + 50000 * fold_id)
  model <- train_ppg_feature_model(
    X_train = X_used[idx_train, , drop = FALSE],
    Y_train = tg$Y_used[idx_train, , drop = FALSE],
    device = device
  )
  U_train <- extract_ppg_features(model, X_used[idx_train, , drop = FALSE], device)
  U_test <- extract_ppg_features(model, X_used[idx_test, , drop = FALSE], device)

  saveRDS(list(fold_id = fold_id, idx_train = idx_train, idx_test = idx_test,
               U_train = U_train, U_test = U_test), out_file)
  cat("[SAVED]", out_file, "|", format(Sys.time()), "\n")
  rm(model, U_train, U_test); gc()
}
cat("Stage 1 done.\n")
