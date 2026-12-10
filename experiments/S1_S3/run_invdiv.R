################################################################################
# (S1)-(S3): fit invDIV B times on the training sample and evaluate the
# predicted conditional mean (MSE) and conditional quantiles (pinball loss,
# tau = 0.1, 0.5, 0.9) in every test environment.
#
# Outcome generator: post-additive f(x, h, eps_Y) = f1(x) + f2(h, eps_Y) in
# (S1) and (S3); unrestricted in (S2), whose outcome is not additive.
# The noise in h is annealed to zero at half of the training epochs.
#
# Usage:  Rscript experiments/S1_S3/run_invdiv.R <S1|S2|S3> [alpha] [noenc]
#   alpha  masking probability (default 0.01; paper: 0.001, 0.01, 0.1)
#   noenc  (S3 only) no encoder for Z: raw Z enters g and h
# Needs:  the data from make_data.R (same output folder).
# Output: <output>/S1_S3/<S>/losses_invDIV_alpha<alpha>[_noenc].csv
#         columns run, i, metric, tau, invDIV. Finished runs are skipped.
# Full mode: B = 10 runs, 5000 epochs. Quick mode: B = 2 runs, 200 epochs.
################################################################################

source("experiments/common/setup.R")
source("experiments/S1_S3/dgps.R")
load_invdiv()

args <- commandArgs(trailingOnly = TRUE)
S <- args[1]
alpha <- if (length(args) >= 2) as.numeric(args[2]) else 0.01
noenc <- length(args) >= 3 && args[3] == "noenc"
stopifnot(S %in% names(SETTINGS), !noenc || S == "S3")

B <- if (QUICK) 2L else 10L
num_epochs <- if (QUICK) 200L else 5000L
lr <- 1e-3
nsample <- 500

cfg <- SETTINGS[[S]]
encoder <- if (noenc) {
  list(z_encoder_type_g = "none", z_encoder_type_h = "none",
       x_encoder_type_h = "none", x_encoder_type_f = "none")
} else cfg$encoder

base <- out_dir("S1_S3", S)
data_dir <- file.path(base, "data")
if (!file.exists(file.path(data_dir, "train.csv"))) {
  stop("No data in ", data_dir, ". Run make_data.R ", S, " first.", call. = FALSE)
}
out_csv <- file.path(base, sprintf("losses_invDIV_alpha%s%s.csv", format(alpha),
                                   if (noenc) "_noenc" else ""))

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

write_run_info(file.path(base, sprintf("run_info_invDIV_alpha%s%s", format(alpha),
                                       if (noenc) "_noenc" else "")),
               list(setting = S, alpha = alpha, generator = cfg$generator,
                    h_noise_anneal = 0.5, B = B, num_epochs = num_epochs, lr = lr,
                    nsample = nsample, seed_train = "777 + run",
                    encoder = paste(names(encoder), unlist(encoder), sep = "=", collapse = "; ")))

done_runs <- if (file.exists(out_csv)) unique(read.csv(out_csv)$run) else integer(0)
cat(sprintf("[%s | invDIV | generator = %s | alpha = %s | B = %d | epochs = %d] -> %s\n",
            S, cfg$generator, format(alpha), B, num_epochs, out_csv))

for (b in setdiff(seq_len(B), done_runs)) {
  t0 <- Sys.time()
  set.seed(SEED_TRAIN + b)
  torch_manual_seed(SEED_TRAIN + b)

  mod <- do.call(invdiv, c(list(
    X = tr$X, Z = tr$Z, Y = tr$Y,
    epsx_dim = 10, epsy_dim = 10, epsh_dim = 10,
    alpha = alpha, num_epochs = num_epochs, num_layer = 3, lr = lr,
    generator = cfg$generator, h_noise_anneal = 0.5,
    standardize = TRUE, silent = TRUE), encoder))

  rows <- list()
  for (e in envs) {
    idx <- which(te$i == e)
    Xt <- te$X[idx, , drop = FALSE]
    Yt <- te$Y[idx]
    m <- as.numeric(predict(mod, Xtest = Xt, type = "mean", nsample = nsample))
    q <- as.matrix(predict(mod, Xtest = Xt, type = "quantile",
                           quantiles = TAU_VEC, nsample = nsample))
    rows[[length(rows) + 1]] <- data.frame(run = b, i = e, metric = "MSE", tau = NA_real_,
                                           invDIV = mse_loss(Yt, m))
    for (j in seq_along(TAU_VEC)) {
      rows[[length(rows) + 1]] <- data.frame(run = b, i = e, metric = "Pinball",
                                             tau = TAU_VEC[j],
                                             invDIV = pinball_loss(Yt, q[, j], TAU_VEC[j]))
    }
  }
  out <- do.call(rbind, rows)
  write.table(out, out_csv, sep = ",", row.names = FALSE,
              col.names = !file.exists(out_csv), append = file.exists(out_csv))
  cat(sprintf("  run %d done (%.1f min)\n", b,
              as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
cat("Finished.\n")
