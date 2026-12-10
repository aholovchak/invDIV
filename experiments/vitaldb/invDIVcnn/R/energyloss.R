#' Energy Loss Calculation
#'
#' This function calculates the energy loss for given tensors. The loss is calculated
#' as the mean of the L2 norms between `x0` and `x` and between `x0` and `xp`,
#' subtracted by half the mean of the L2 norm between `x` and `xp`.
#'
#' @param x0 A tensor representing the target values.
#' @param x A tensor representing the model's stochastic predictions.
#' @param xp A tensor representing another draw of the model's stochastic predictions.
#' @param verbose A boolean indicating whether to return prediction loss s1 = E(||x0-x||) and variance loss s2 = E(||x-xp||).
#'
#' @return A vector containing the calculated energy loss, `s1`, and `s2`, or a scalar representing the calculated energy loss.
#'
#' @keywords internal
#'
energyloss <- function(x0, x, xp, verbose = FALSE) {
  s1 <- torch_mean(torch_norm(x - x0, 2, dim = 2)) / 2 + torch_mean(torch_norm(xp - x0, 2, dim = 2)) / 2
  s2 <- torch_mean(torch_norm(x - xp, 2, dim = 2))
  # E||x0 - x|| - 1/2 * E ||x - xp|| -> {1/2 E ||x0 - x|| + 1/2 E ||x0 - xp||} - 1/2 * E ||x - xp||
  if (verbose) {
    return(c((s1 - s2 / 2), s1, s2))
  } else {
    return(s1 - s2 / 2)
  }
}

energyloss2 <- function(x0, x00, x, xp, verbose = FALSE) {
  s1 <- torch_mean(torch_norm(x - x0, 2, dim = 2)) / 4 + torch_mean(torch_norm(xp - x0, 2, dim = 2)) / 4 +
    torch_mean(torch_norm(x - x00, 2, dim = 2)) / 4 + torch_mean(torch_norm(xp - x00, 2, dim = 2)) / 4
  s2 <- torch_mean(torch_norm(x - xp, 2, dim = 2))
  if (verbose) {
    return(c((s1 - s2 / 2), s1, s2))
  } else {
    return(s1 - s2 / 2)
  }
}

energyloss_half <- function(x0, x, verbose = FALSE) {
  n <- dim(x0)[1]
  s1 <- torch_mean(torch_norm(x[1:ceiling(n/2), ] - x0[1:ceiling(n/2), ], 2, dim = 2)) / 2 +
    torch_mean(torch_norm(x[ceiling(n/2+1):n, ] - x0[ceiling(n/2+1):n, ], 2, dim = 2)) / 2
  s2 <- torch_mean(torch_norm(x[1:ceiling(n/2), ] - x[ceiling(n/2+1):n, ], 2, dim = 2))
  if (verbose) {
    return(c((s1 - s2 / 2), s1, s2))
  } else {
    return(s1 - s2 / 2)
  }
}

energydistance <- function(x0, x, xp, verbose = FALSE) {
  s1 <- torch_mean(torch_norm(x - x0, 2, dim = 2)) / 2 + torch_mean(torch_norm(xp - x0, 2, dim = 2)) / 2
  s2 <- torch_mean(torch_norm(x - xp, 2, dim = 2))
  n_x0 <- length(x0[,1])
  s3 <- torch_mean(torch_norm(x0[1:(n_x0/2)] - x0[((n_x0)/2 + 1):n_x0], 2, dim = 2))
  if (verbose) {
    return(c((s1 - s2 / 2 - s3 / 2), s1, s2))
  } else {
    return(s1 - s2 / 2 - s3 / 2)
  }
}

energyloss_new <- function(x0, x, xp, xpp, verbose = FALSE) {
  s1 <- torch_mean(torch_norm(x - x0, 2, dim = 2))
  s2 <- torch_mean(torch_norm(x - xp, 2, dim = 2)) + torch_mean(torch_norm(x0 - xpp, 2, dim = 2))
  if (verbose) {
    return(c((s1 - s2 / 2), s1, s2))
  } else {
    return(s1 - s2 / 2)
  }
}
