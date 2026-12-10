################################################################################
# (S4) Sigmoid benchmark: data generation.
#
# Model (one draw per observation):
#   (e, V, W) ~ N(0, Sigma), Sigma = [1 .5 0; .5 1 0; 0 0 1]
#   X = Phi((W + V) / sqrt(2)),  Z = Phi(W)
#   Y = f0(X) + e,  f0(x) = log(|16 x - 8| + 1) sign(x - 1/2)
# The error e is correlated with V, so X is endogenous; Z is an instrument.
#
# Under do(X = x) we have Y = f0(x) + e with e ~ N(0, 1). Hence the
# interventional mean is f0(x) and the tau-quantile is f0(x) + qnorm(tau).
# These are stored on a fixed grid of 1000 points in [0, 1].
#
# Seeds: training sample of size n uses set.seed(10000 + n).
#
# Usage (from the repository root):
#   Rscript experiments/S4/make_data.R [out_dir]
# Default out_dir: <INVDIV_OUTPUT>/S4/data. The data used in the paper are
# stored in results/S4/data/.
################################################################################

source("experiments/common/setup.R")

args <- commandArgs(trailingOnly = TRUE)
data_out <- if (length(args) >= 1) args[1] else out_dir("S4", "data")
dir.create(data_out, showWarnings = FALSE, recursive = TRUE)

f0 <- function(x) log(abs(16 * x - 8) + 1) * sign(x - 0.5)

make_sigmoid_design <- function(n, seed) {
  set.seed(seed)
  Sigma <- matrix(c(1.0, 0.5, 0.0,
                    0.5, 1.0, 0.0,
                    0.0, 0.0, 1.0), nrow = 3, byrow = TRUE)
  U <- matrix(rnorm(n * 3), nrow = n, ncol = 3)
  EVW <- U %*% chol(Sigma)
  e <- EVW[, 1]; V <- EVW[, 2]; W <- EVW[, 3]
  X <- pnorm((W + V) / sqrt(2))
  Z <- pnorm(W)
  hX <- f0(X)
  data.frame(Y = hX + e, X = X, Z = Z, h_true = hX, e = e)
}

make_sigmoid_grid <- function(n_grid = 1000, tau_vec = c(0.1, 0.5, 0.9)) {
  x <- seq(0, 1, length.out = n_grid)
  out <- data.frame(X = x, h_true = f0(x))
  for (tau in tau_vec) out[[paste0("q", round(100 * tau))]] <- f0(x) + qnorm(tau)
  out
}

for (n in c(1000, 5000, 10000)) {
  write.csv(make_sigmoid_design(n, seed = 10000 + n),
            file.path(data_out, paste0("sigmoid_train_n", n, ".csv")), row.names = FALSE)
}
write.csv(make_sigmoid_grid(), file.path(data_out, "sigmoid_test_grid.csv"), row.names = FALSE)

cat("S4 data written to", data_out, "\n")
