################################################################################
# Prediction Function for a DIV Model Object
################################################################################

#' Prediction Function for a DIV Model Object
#'
#' This function computes predictions from a trained DIV model.
#'
#' Important:
#' object$DIV_f() from div() expects Xtest on original/raw scale.
#' It internally standardizes X/W and returns Y on original scale.
#'
#' @param object A trained DIV model returned from div().
#' @param Xtest A matrix or data frame representing predictors in the test set.
#' @param Wtest Optional matrix or data frame representing exogenous predictors in the test set.
#' @param type Prediction type: "mean", "sample", "quantile", or "quantiles".
#' @param trim Proportion of extreme values to trim when calculating the mean.
#' @param quantiles Quantiles to estimate if type is "quantile" or "quantiles".
#' @param nsample Number of Monte Carlo samples.
#' @param pred_batch_size Batch size used during prediction.
#' @param drop Whether to drop dimensions of length 1 from the output.
#' @param ... Additional arguments.
#'
#' @return A vector, matrix, or array of predictions.
#'
#' @export

predict.DIV <- function(object,
                        Xtest,
                        Wtest = NULL,
                        type = c("mean", "sample", "quantile", "quantiles"),
                        trim = 0.05,
                        quantiles = 0.1 * (1:9),
                        nsample = 200,
                        pred_batch_size = 2048,
                        drop = TRUE,
                        ...) {
  
  # --------------------------------------------------------------------------
  # Torch guard
  # --------------------------------------------------------------------------
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop(
      "This function requires the 'torch' package. Install it with install.packages('torch').",
      call. = FALSE
    )
  }
  
  torch_ok <- tryCatch({
    tmp <- torch::torch_tensor(1)
    invisible(tmp)
    TRUE
  }, error = function(e) {
    message("Torch smoke test failed: ", conditionMessage(e))
    FALSE
  })
  
  if (!isTRUE(torch_ok)) {
    stop("Torch backend is not usable in this R session.", call. = FALSE)
  }
  
  # --------------------------------------------------------------------------
  # Validate arguments
  # --------------------------------------------------------------------------
  type <- match.arg(type)
  
  assert_numeric(trim, lower = 0, upper = 0.5)
  assert_count(nsample)
  assert_numeric(quantiles, lower = 0, upper = 1)
  assert_logical(drop)
  
  Xtest <- check_input(Xtest)
  
  if (!is.null(Wtest)) {
    Wtest <- check_input(Wtest)
  }
  
  if (ncol(object$X) != ncol(Xtest)) {
    stop("'Xtest' should contain the same number of variables as used for training.")
  }
  
  if (!is.null(object$W) && is.null(Wtest)) {
    stop("Exogenous predictors W were used during training. Provide Wtest.")
  }
  
  if (is.null(object$W) && !is.null(Wtest)) {
    warning("Wtest was provided, but the DIV model was trained without W. Ignoring Wtest.")
    Wtest <- NULL
  }
  
  if (!is.null(Wtest) && ncol(object$W) != ncol(Wtest)) {
    stop("'Wtest' should contain the same number of variables as used for training.")
  }
  
  if (!is.null(Wtest) && nrow(Wtest) != nrow(Xtest)) {
    stop("'Xtest' and 'Wtest' should have the same number of rows.")
  }
  
  # --------------------------------------------------------------------------
  # Critical scaling rule:
  #
  # Do NOT standardize Xtest here.
  # Do NOT unstandardize predictions here.
  #
  # object$DIV_f() already does:
  #   raw X -> standardized X -> DIV_fit$DIV_f()
  #   standardized Y -> original-scale Y
  # --------------------------------------------------------------------------
  
  n <- nrow(Xtest)
  out_dim_y <- ncol(object$Y)
  
  if (is.null(pred_batch_size) || pred_batch_size >= n) {
    pred_batch_size <- n
  }
  
  starts <- seq(1, n, by = pred_batch_size)
  
  Yhat <- array(
    NA_real_,
    dim = c(n, out_dim_y, nsample)
  )
  
  # --------------------------------------------------------------------------
  # Monte Carlo prediction
  # --------------------------------------------------------------------------
  for (sam in seq_len(nsample)) {
    
    pred_s <- matrix(
      NA_real_,
      nrow = n,
      ncol = out_dim_y
    )
    
    for (st in starts) {
      en <- min(st + pred_batch_size - 1, n)
      idx <- st:en
      
      if (!is.null(Wtest)) {
        pred_batch <- object$DIV_f(
          x = Xtest[idx, , drop = FALSE],
          w = Wtest[idx, , drop = FALSE],
          original_scale = TRUE
        )
      } else {
        pred_batch <- object$DIV_f(
          x = Xtest[idx, , drop = FALSE],
          original_scale = TRUE
        )
      }
      
      pred_s[idx, ] <- matrix(
        as.numeric(pred_batch),
        nrow = length(idx),
        ncol = out_dim_y
      )
    }
    
    Yhat[, , sam] <- pred_s
  }
  
  process_output_DIV(
    Yhat = Yhat,
    type = type,
    quantiles = quantiles,
    trim = trim,
    drop = drop
  )
}


################################################################################
# Helper used inside predict.DIV
################################################################################

process_output_DIV <- function(Yhat,
                               type,
                               quantiles,
                               trim,
                               drop) {
  
  if (type == "sample") {
    dimnames(Yhat)[[3]] <- paste0("sample_", seq_len(dim(Yhat)[3]))
    
    if (drop) {
      return(drop(Yhat))
    } else {
      return(Yhat)
    }
  }
  
  if (type == "mean") {
    out <- apply(
      Yhat,
      MARGIN = c(1, 2),
      FUN = mean,
      trim = trim,
      na.rm = TRUE
    )
    
    if (drop) {
      return(drop(out))
    } else {
      return(out)
    }
  }
  
  if (type %in% c("quantile", "quantiles")) {
    
    out <- apply(
      Yhat,
      MARGIN = c(1, 2),
      FUN = stats::quantile,
      probs = quantiles,
      na.rm = TRUE,
      names = FALSE
    )
    
    # apply returns:
    #   [quantile, observation, outcome]
    #
    # Convert to:
    #   [observation, outcome, quantile]
    if (length(quantiles) == 1) {
      out <- matrix(
        out,
        nrow = dim(Yhat)[1],
        ncol = dim(Yhat)[2]
      )
    } else {
      out <- aperm(out, c(2, 3, 1))
      
      dimnames(out)[[3]] <- paste0(
        "q",
        sprintf("%02d", round(100 * quantiles))
      )
    }
    
    if (drop) {
      return(drop(out))
    } else {
      return(out)
    }
  }
  
  stop("Unknown prediction type.")
}