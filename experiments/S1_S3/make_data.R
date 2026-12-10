################################################################################
# (S1)-(S3): generate the training sample and the test samples.
#
# One training sample of size n = 5000 from the training environment e = 1
# (seed 2302 + 1) and one test sample of size n per test environment
# e in {0.25, 1, 3, 5, 10, 15, 20, 25} (seed 2302 + 100 + round(1000 * e)).
# The same samples are used by all methods and all runs.
#
# Usage:  Rscript experiments/S1_S3/make_data.R <S1|S2|S3>
# Output: <output>/S1_S3/<S>/data/{train,test}.csv
#         In quick mode n = 500.
################################################################################

source("experiments/common/setup.R")
source("experiments/S1_S3/dgps.R")

S <- commandArgs(trailingOnly = TRUE)[1]
stopifnot(S %in% names(SETTINGS))
dgp <- SETTINGS[[S]]$dgp
n <- if (QUICK) 500L else N_TRAIN

as_matrix_named <- function(x, prefix) {
  if (is.null(dim(x))) x <- matrix(x, ncol = 1)
  x <- as.matrix(x)
  if (is.null(colnames(x))) colnames(x) <- paste0(prefix, seq_len(ncol(x)))
  x
}

# Same column layout as the original runner: i, obs, X*, Z*, Y, U1, U2
dgp_to_df <- function(dat, i) {
  X <- as_matrix_named(dat$X, "X")
  Z <- as_matrix_named(dat$Z, "Z")
  out <- data.frame(i = i, obs = seq_along(dat$Y), X, Z, Y = as.numeric(dat$Y))
  if (!is.null(dat$eps_H)) {
    out <- cbind(out, as_matrix_named(dat$eps_H, "epsH"))   # hidden U1, U2
  }
  out
}

set.seed(SEED_DATA + 1L)
train <- dgp_to_df(dgp(n, i = I_TRAIN), I_TRAIN)

test <- do.call(rbind, lapply(ENVS, function(e) {
  set.seed(SEED_DATA + 100L + round(1000 * e))
  dgp_to_df(dgp(n, i = e), e)
}))

d <- out_dir("S1_S3", S, "data")
write.csv(train, file.path(d, "train.csv"), row.names = FALSE)
write.csv(test, file.path(d, "test.csv"), row.names = FALSE)
write_run_info(d, list(setting = S, n = n, envs = ENVS, i_train = I_TRAIN,
                       seed_data = SEED_DATA))
cat(sprintf("[%s] train n = %d, test n = %d per environment -> %s\n", S, n, n, d))
