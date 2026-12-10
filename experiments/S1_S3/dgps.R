################################################################################
# Data-generating processes for (S1)-(S3) and the oracle (causal) predictors.
# Copied from the original experiment code (R/02_dgps.R); only the functions
# used in the paper are kept.
#
# Each dgp(n, i) draws n observations in environment e = i. The environment
# changes the distribution of the instrument Z only; the hidden variables
# (U1, U2) and the outcome noise have the same distribution in every
# environment.
################################################################################

row_quantiles <- function(mat, probs, type = 8) {
  if (requireNamespace("matrixStats", quietly = TRUE)) {
    return(matrixStats::rowQuantiles(mat, probs = probs, type = type))
  }
  t(apply(mat, 1, stats::quantile, probs = probs, type = type))
}

# ---------- (S1): additive noise outcome ----------

dgp4b <- function(n, i) {
  U1 <- rnorm(n)
  U2 <- rnorm(n)

  Z <- rnorm(n) * (1/sqrt(i)) + (i - 1) * 0.2
  X1 <- Z + U1
  X2 <- Z + U2

  f0_fun <- function(x1, x2) 3 * x1 + x2
  g0_fun <- function(u1, u2) 1 * u1 - 2 * u2

  g0 <- g0_fun(U1, U2)
  f0 <- f0_fun(X1, X2)

  Y <- 4 * tanh(f0) + g0 + rnorm(n)
  return(list(Z = Z, X = cbind(X1, X2), Y = Y, eps_H = cbind(U1, U2), f0 = f0, g0 = g0))
}

# For dgp4b: simulate Y | do(X) draws (n x nsim)
sample_y_do_dgp4b <- function(X, nsim = 2000) {
  X <- as.matrix(X)
  X1 <- X[, 1]
  X2 <- X[, 2]
  n  <- nrow(X)
  
  a <- 3 * X1 + X2  # f0(x)
  eps <- matrix(rnorm(n * nsim), n, nsim)
  # g0 = U1 - 2 * U2 with U1,U2 ~ N(0,1) independent  => g0 ~ N(0,5)
  g0 <- matrix(rnorm(n * nsim, sd = sqrt(5)), n, nsim)
  4 * tanh(a) + g0 + eps
}

# Oracle causal targets for dgp4b: mean + quantiles under do(X)
oracle_do_dgp4b <- function(X, tau_vec = c(0.1, 0.5, 0.9), nsim = 2000, type = 8) {
  Ysim <- sample_y_do_dgp4b(X, nsim = nsim)
  mu <- rowMeans(Ysim)
  qs <- row_quantiles(Ysim, probs = tau_vec, type = type)
  colnames(qs) <- paste0("tau", tau_vec)
  list(mean = mu, quantiles = qs)
}

####################################################################################
# ---------- (S2): non-additive outcome ----------

dgp4c <- function(n, i) {
  U1 <- rnorm(n)
  U2 <- rnorm(n)
  
  Z <- rnorm(n) * (1/sqrt(i)) + (i - 1) * 0.2
  X1 <- Z + U1
  X2 <- Z + U2
  
  f0_fun <- function(x1, x2) 3 * x1 + x2
  g0_fun <- function(u1, u2) 1 * u1 - 2 * u2
  
  g0 <- g0_fun(U1, U2)
  f0 <- f0_fun(X1, X2)
  
  Y <- log(1 + exp(f0 + g0 + rnorm(n)))
  return(list(Z = Z, X = cbind(X1, X2), Y = Y, eps_H = cbind(U1, U2), f0 = f0, g0 = g0))
}

# For dgp4c: simulate Y | do(X) draws (n x nsim)
softplus <- function(x) {
  log1p(exp(-abs(x))) + pmax(x, 0)
}

sample_y_do_dgp4c <- function(X, nsim = 2000) {
  X <- as.matrix(X)
  X1 <- X[, 1]
  X2 <- X[, 2]
  n  <- nrow(X)
  
  a <- 3 * X1 + X2
  
  noise <- matrix(
    rnorm(n * nsim, sd = sqrt(6)),
    nrow = n,
    ncol = nsim
  )
  
  eta <- matrix(a, nrow = n, ncol = nsim) + noise
  
  softplus(eta)
}

# Oracle causal targets for dgp4c: mean + quantiles under do(X)
oracle_do_dgp4c <- function(X, tau_vec = c(0.1, 0.5, 0.9), nsim = 2000, type = 8) {
  Ysim <- sample_y_do_dgp4c(X, nsim = nsim)
  mu <- rowMeans(Ysim)
  qs <- row_quantiles(Ysim, probs = tau_vec, type = type)
  colnames(qs) <- paste0("tau", tau_vec)
  list(mean = mu, quantiles = qs)
}

# ---------- (S3): high-dimensional instrument, shift of a representation of Z ----------

make_dgp_hdZ_mlp_reprshift <- function(q = 10,
                                       seed_basis = 1,
                                       shift_scale = 0.25,
                                       sigma_z = 1.0,
                                       repr_scale = 1.0) {
  stopifnot(q >= 3)
  
  set.seed(seed_basis)
  v  <- rnorm(q); v  <- v / sqrt(sum(v^2))
  u1 <- rnorm(q); u1 <- u1 - sum(u1 * v) * v; u1 <- u1 / sqrt(sum(u1^2))
  u2 <- rnorm(q); u2 <- u2 - sum(u2 * v) * v - sum(u2 * u1) * u1
  u2 <- u2 / sqrt(sum(u2^2))
  
  # much milder hidden directions
  W <- rbind(
    0.25 * v,
    0.20 * v + 0.15 * u1,
    0.20 * v - 0.15 * u1,
    -0.15 * v + 0.20 * u2
  )
  b <- c(0, -0.15, 0.15, 0)
  w <- c(1.0, 0.7, -0.7, 0.5)
  
  phi <- function(Z) {
    Z <- as.matrix(Z)
    H <- tanh(Z %*% t(W) + matrix(b, nrow(Z), length(b), byrow = TRUE))
    # linear skip along the relevant direction prevents collapse
    repr_scale * (0.8 * as.numeric(H %*% w) + 0.6 * as.numeric(Z %*% v))
  }
  
  function(n, i) {
    U1 <- rnorm(n)
    U2 <- rnorm(n)
    
    # IMPORTANT: constant variance, only mean shift
    mu_i <- shift_scale * (i - 1) * v
    Z <- matrix(rnorm(n * q, sd = sigma_z), nrow = n, ncol = q)
    Z <- sweep(Z, 2, mu_i, FUN = "+")
    colnames(Z) <- paste0("Z", seq_len(q))
    
    r <- phi(Z)
    
    X1 <- r + U1
    X2 <- r + U2
    X  <- cbind(X1 = X1, X2 = X2)
    
    f0 <- 3 * X1 + X2
    g0 <- U1 - 2 * U2
    Y  <- 4 * tanh(f0) + g0 + rnorm(n)
    
    list(
      i = i,
      Z = Z,
      X = X,
      Y = Y,
      eps_H = cbind(U1 = U1, U2 = U2),
      f0 = f0,
      g0 = g0,
      r = r
    )
  }
}

oracle_do_reprshift <- function(X,
                                tau_vec = c(0.1, 0.5, 0.9),
                                nsim = NULL,
                                type = 8) {
  X <- as.matrix(X)
  X1 <- X[, 1]
  X2 <- X[, 2]
  
  mu <- 4 * tanh(3 * X1 + X2)
  sigma <- sqrt(6)
  
  qs <- sapply(
    tau_vec,
    function(tau) mu + sigma * qnorm(tau)
  )
  
  colnames(qs) <- paste0("tau", tau_vec)
  
  list(
    mean = mu,
    quantiles = qs
  )
}

# (S3) DGP of the paper: q = 10
dgp_mlpq10 <- make_dgp_hdZ_mlp_reprshift(q = 10, seed_basis = 1, shift_scale = 0.25,
                                         sigma_z = 1.0, repr_scale = 1.0)

# ---------- settings ----------
# name in the paper, DGP, oracle, prefix of the figure files, outcome generator
SETTINGS <- list(
  S1 = list(dgp = function(n, i) dgp4b(n, i), oracle = function(X, tau_vec) oracle_do_dgp4b(X, tau_vec),
            prefix = "s1", generator = "post_additive", encoder = list(),
            encoder_DIV = list()),
  S2 = list(dgp = function(n, i) dgp4c(n, i), oracle = function(X, tau_vec) oracle_do_dgp4c(X, tau_vec),
            prefix = "s2", generator = "unrestricted", encoder = list(),
            encoder_DIV = list()),
  S3 = list(dgp = function(n, i) dgp_mlpq10(n, i), oracle = function(X, tau_vec) oracle_do_reprshift(X, tau_vec),
            prefix = "mlpq10", generator = "post_additive",
            encoder = list(z_encoder_type_g = "mlp", z_encoder_type_h = "mlp",
                           x_encoder_type_h = "none", x_encoder_type_f = "none",
                           z_emb_dim_g = 2, z_emb_dim_h = 2),
            encoder_DIV = list(z_encoder_type_g = "mlp", x_encoder_type_f = "none", z_emb_dim_g = 2))
)

# Common design of (S1)-(S3)
N_TRAIN <- 5000
I_TRAIN <- 1
ENVS <- c(0.25, 1, 3, 5, 10, 15, 20, 25)
TAU_VEC <- c(0.1, 0.5, 0.9)
SEED_DATA <- 2302    # data: train seed 2302 + 1, test seed 2302 + 100 + round(1000 * e)
SEED_TRAIN <- 777    # fit of run b: seed 777 + b
