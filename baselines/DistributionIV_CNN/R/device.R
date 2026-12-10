#' Determine Device for Torch Computations
#'
#' This function selects the most appropriate device (e.g., CUDA, MPS, or CPU)
#' for Torch computations based on system availability.
#'
#' @keywords internal
#' @noRd
use_device <- function() {
  if (!requireNamespace("torch", quietly = TRUE)) {
    stop("The torch package is required.", call. = FALSE)
  }
  
  torch_ok <- tryCatch({
    tmp <- torch::torch_tensor(1)
    invisible(tmp)
    TRUE
  }, error = function(e) {
    FALSE
  })
  
  if (!torch_ok) {
    stop("Torch backend is not usable in this R session.", call. = FALSE)
  }
  
  if (isTRUE(torch::cuda_is_available())) {
    torch::torch_device("cuda")
  } else {
    torch::torch_device("cpu")
  }
}