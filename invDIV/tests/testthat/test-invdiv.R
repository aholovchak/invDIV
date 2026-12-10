sim <- function(n = 200) {
  Z <- rnorm(n); U <- rnorm(n)
  X <- Z + U
  Y <- X + U + rnorm(n)
  list(Z = Z, X = X, Y = Y)
}

test_that("invdiv fits and predicts with the default (paper) settings", {
  options(invDIV.device = "cpu")
  set.seed(1); torch::torch_manual_seed(1)
  d <- sim()
  fit <- invdiv(Z = d$Z, X = d$X, Y = d$Y, epsx_dim = 5, epsh_dim = 5, epsy_dim = 5,
                num_epochs = 20, silent = TRUE)
  expect_s3_class(fit, "invDIV")
  expect_identical(fit$generator, "post_additive")
  expect_equal(fit$h_noise_anneal, 0.5)
  expect_s3_class(fit$gen_f, "model_f_pa")
  m <- predict(fit, Xtest = matrix(c(-1, 0, 1)), type = "mean", nsample = 50)
  q <- predict(fit, Xtest = matrix(c(-1, 0, 1)), type = "quantile",
               quantiles = c(0.1, 0.9), nsample = 50)
  expect_equal(nrow(as.matrix(m)), 3)
  expect_equal(dim(as.matrix(q)), c(3, 2))
  expect_true(all(q[, 1] <= q[, 2]))
})

test_that("annealing makes h deterministic after training", {
  options(invDIV.device = "cpu")
  set.seed(2); torch::torch_manual_seed(2)
  d <- sim()
  fit <- invdiv(Z = d$Z, X = d$X, Y = d$Y, epsx_dim = 5, epsh_dim = 5, epsy_dim = 5,
                num_epochs = 10, silent = TRUE)
  expect_equal(fit$gen_h$noise_scale, 0)
  h1 <- fit$DIV_h(matrix(d$X[1:5]), matrix(d$Z[1:5]))
  h2 <- fit$DIV_h(matrix(d$X[1:5]), matrix(d$Z[1:5]))
  expect_equal(h1, h2)
})

test_that("unrestricted generator without annealing is available", {
  options(invDIV.device = "cpu")
  set.seed(3); torch::torch_manual_seed(3)
  d <- sim()
  fit <- invdiv(Z = d$Z, X = d$X, Y = d$Y, epsx_dim = 5, epsh_dim = 5, epsy_dim = 5,
                num_epochs = 10, silent = TRUE, generator = "unrestricted",
                h_noise_anneal = NULL)
  expect_s3_class(fit$gen_f, "model_f")
  expect_equal(fit$gen_h$noise_scale, 1)
})

test_that("unequal sample sizes are rejected", {
  expect_error(invdiv(Z = rnorm(10), X = rnorm(11), Y = rnorm(10), num_epochs = 1,
                      silent = TRUE))
})
