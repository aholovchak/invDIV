#' Determine the Best Device for Torch Computations
#'
#' This is an internal function that selects the most appropriate device
#' (CUDA, MPS, or CPU) for Torch computations based on system availability.
#' The choice can be fixed with options(invDIV.device = "cpu").
#'
#' @keywords internal
#' @noRd
use_device <- function() {
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop("Package 'torch' is required.", call. = FALSE)
  }
  
  # Optional override, e.g. options(invDIV.device = "cpu")
  dev <- getOption("invDIV.device")
  if (!is.null(dev)) {
    return(torch::torch_device(dev))
  }
  
  if (torch::cuda_is_available()) {
    return(torch::torch_device("cuda"))
  }
  
  mps_available <- tryCatch(
    {
      exists("backends_mps_is_available", envir = asNamespace("torch")) &&
        torch::backends_mps_is_available()
    },
    error = function(e) FALSE
  )
  
  if (isTRUE(mps_available)) {
    return(torch::torch_device("mps"))
  }
  
  torch::torch_device("cpu")
}