#' Prediction Function for a DIV Model Object
#'
#' This function computes predictions from a trained DIV model. It allows for
#' the generation of point estimates, quantiles, or samples from the estimated distribution.
#' If the model includes exogenous predictors, both conditional and marginal estimates,
#' quantiles, or samples can be computed.
#'
#' @param object A trained DIV model returned from div or divfit functions.
#' @param Xtest A matrix or data frame representing predictors in the test set.
#' @param type The type of prediction to make:
#'   * `mean`: for point estimates (the default).
#'   * `sample`: for samples from the estimated distribution.
#'   * `quantile`/`quantiles`: for quantiles of the estimated distribution.
#' @param trim The proportion of extreme values to trim when calculating the mean (default: 0.05).
#' @param quantiles The quantiles to estimate if type is `quantile` (default: 0.1*(1:9)).
#' @param nsample The number of samples to draw if type is `sample` (default: 200).
#' @param drop A boolean indicating whether to drop dimensions of length 1 from the output (default: TRUE).
#' @param ... additional arguments (currently ignored).
#' @return A vector or matrix/array of predictions.
#'
#' @examples
#' # Simulate data -------------------------------------------------------------
#' p_Z <- 4
#' p_X <- 2
#'
#' set.seed(2209)
#' n_train <- 1000
#' Z <- matrix(rnorm(n_train * p_Z, mean = 2), ncol = p_Z)
#' H <- rnorm(n_train, mean = 0, sd = 1.5)
#' X1 <- 0.1 * (Z[, 1] + rnorm(n_train, sd = 0.1)) ^ 2 +
#'  (Z[, 2] + rnorm(n_train, sd = 1)) ^ 2 + H + rnorm(n_train, sd = 0.1)
#' X2 <- 0.5 * (Z[, 3] + Z[, 4]) ^ 2 + 0.1 * H ^ 2 + rnorm(n_train, sd = 0.1)
#' X <- matrix(cbind(X1, X2), ncol = p_X)
#' Y <- 0.5 * X[, 1] + 0.2 * (X[, 2] + rnorm(n_train, sd = 0.2) + H) ^ 2 +
#'  rnorm(n_train, sd = 0.1)

#' n_test <- n_train
#' Ztest <- matrix(rnorm(n_test * p_Z, mean = 2), ncol = p_Z)
#' Htest <- rnorm(n_test, mean = 0, sd = 1.5)
#' X1test <- 0.1 * (Ztest[, 1] + rnorm(n_test, sd = 0.1)) ^ 2 +
#'  (Ztest[, 2] + rnorm(n_test, sd = 1)) ^ 2 + Htest + rnorm(n_test, sd = 0.1)
#' X2test <- 0.5 * (Ztest[, 3] + Ztest[, 4]) ^ 2 + 0.1 * Htest ^ 2 + rnorm(n_test, sd = 0.1)
#' Xtest <- matrix(cbind(X1test, X2test), ncol = p_X)
#' Ytest <- 0.5 * Xtest[, 1] + 0.2 * (Xtest[, 2] + rnorm(n_test, sd = 0.2) + Htest) ^ 2 +
#'  rnorm(n_test, sd = 0.1)
#'
#' # Fit DIV model -------------------------------------------------------------
#' # Consider increasing number of epochs. Here: num_epochs = 100 for fast computation only.
#' DIV_model <- div(Z = Z, X = X, Y = Y, num_epochs = 100)
#' print(DIV_model)
#'
#' # Prediction on test data ---------------------------------------------------
#' Yhat <- predict(object = DIV_model, Xtest = Xtest, type = "mean")
#' cat("\n Correlation between predicted and realized values: ", signif(cor(Yhat, Ytest), 3))
#' plot(Yhat, Ytest, xlab = "model prediction", ylab = "observation")

#' # Quantile prediction -------------------------------------------------------
#' Yhat_quant <- predict(object = DIV_model, Xtest = Xtest, type = "quantile")
#' ord <- order(Yhat)
#' matplot(Yhat[ord], Yhat_quant[ord,], type = "l", col = 2, lty = 1,
#' xlab = "model prediction", ylab = "observation")
#' points(Yhat[ord], Ytest[ord], pch = 20, cex = 0.5)
#'
#' #' # Sampling from estimated model ---------------------------------------------
#' Ysample <- predict(object = DIV_model, Xtest = Xtest, type = "sample", nsample = 1)
#'
#' #' # Plots of realized & sampled values against first variable -----------------
#' oldpar <- par()
#' par(mfrow = c(1, 2))
#' plot(Xtest[, 1], Ytest, xlab = "Predictor Variable 1", ylab = "Observation")
#' plot(Xtest[, 1], Ysample, xlab = "Predictor Variable 1", ylab = "Model sample")
#' par(oldpar)
#'
#' @importFrom stats quantile sd
################################################################################
# Prediction Function for an invDIV Model Object
################################################################################

#' @export
predict.invDIV <- function(object,
                           Xtest,
                           type = c("mean", "sample", "quantile")[1],
                           trim = 0.05,
                           quantiles = 0.1 * (1:9),
                           nsample = 200,
                           drop = TRUE,
                           pred_batch_size = 2048,
                           ...) {
  
  if (!(type %in% c("mean", "sample", "quantile", "quantiles"))) {
    stop("Type must be one of 'mean', 'sample', or 'quantile'.")
  }
  
  if (type == "quantiles") {
    type <- "quantile"
  }
  
  assert_numeric(trim, lower = 0, upper = 0.5)
  assert_count(nsample)
  assert_numeric(quantiles, lower = 0, upper = 1)
  assert_logical(drop)
  
  Xtest <- check_input(Xtest)
  
  if (length(object$muX) != ncol(Xtest)) {
    stop("'Xtest' should contain the same number of variables as used for training.")
  }
  
  n <- nrow(Xtest)
  out_dim <- object$gen_f$out_dim
  
  if (is.null(pred_batch_size) || pred_batch_size >= n) {
    pred_batch_size <- n
  }
  
  starts <- seq(1, n, by = pred_batch_size)
  
  Yhat <- array(
    NA_real_,
    dim = c(n, out_dim, nsample)
  )
  
  object$gen_f$eval()
  
  for (sam in seq_len(nsample)) {
    
    pred_s <- matrix(
      NA_real_,
      nrow = n,
      ncol = out_dim
    )
    
    for (st in starts) {
      en <- min(st + pred_batch_size - 1, n)
      idx <- st:en
      
      # Important:
      # object$DIV_f() expects raw X on original input scale.
      # It handles standardization internally.
      pred_s[idx, ] <- object$DIV_f(
        x = Xtest[idx, , drop = FALSE],
        original_scale = TRUE
      )
    }
    
    Yhat[, , sam] <- pred_s
  }
  
  process_output_invDIV(
    Yhat = Yhat,
    type = type,
    quantiles = quantiles,
    trim = trim,
    drop = drop
  )
}


################################################################################
# Helper for predict.invDIV
################################################################################

process_output_invDIV <- function(Yhat,
                                  type,
                                  quantiles,
                                  trim,
                                  drop) {
  
  if (type == "sample") {
    dimnames(Yhat)[[3]] <- paste0("sample_", seq_len(dim(Yhat)[3]))
    return(if (drop) drop(Yhat) else Yhat)
  }
  
  if (type == "mean") {
    out <- apply(
      Yhat,
      1:(length(dim(Yhat)) - 1),
      mean,
      trim = trim,
      na.rm = TRUE
    )
    
    return(if (drop) drop(out) else out)
  }
  
  if (type == "quantile") {
    
    if (length(quantiles) == 1) {
      out <- apply(
        Yhat,
        1:(length(dim(Yhat)) - 1),
        stats::quantile,
        probs = quantiles,
        na.rm = TRUE,
        names = FALSE
      )
      
      return(if (drop) drop(out) else out)
    }
    
    out <- apply(
      Yhat,
      1:(length(dim(Yhat)) - 1),
      stats::quantile,
      probs = quantiles,
      na.rm = TRUE,
      names = FALSE
    )
    
    # apply returns: quantile x n x out_dim
    # convert to: n x out_dim x quantile
    out <- aperm(out, c(2, 3, 1))
    
    dimnames(out)[[3]] <- paste0(
      "q",
      sprintf("%02d", round(100 * quantiles))
    )
    
    return(if (drop) drop(out) else out)
  }
}