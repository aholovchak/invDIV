################################################################################
# Noise annealing for h: H_hat = h(X, Z, s_t * eps_H), with the scale s_t
# decreasing linearly from 1 (epoch 1) to 0 at epoch ANNEAL_FRAC * num_epochs
# (default 0.5), and s_t = 0 afterwards. The final h is deterministic.
#
# Implementation (nothing in the repo is modified; bindings in the loaded
# invDIV namespace are replaced):
#   - model_h: subclass whose forward multiplies eps_h by self$noise_scale
#     (so DIV_h of the fitted object is deterministic after training);
#   - train_gen_hf: copy that sets gen_h$noise_scale at the start of each epoch.
################################################################################

local({
  ns <- asNamespace("invDIV")
  frac <- as.numeric(Sys.getenv("ANNEAL_FRAC", unset = "0.5"))

  base_h <- get("model_h", envir = ns)
  model_h_anneal <- torch::nn_module(
    "model_h_anneal",
    inherit = base_h,
    initialize = function(...) {
      super$initialize(...)
      self$noise_scale <- 1
    },
    forward = function(X_input, Z, eps_h) {
      super$forward(X_input, Z, eps_h * self$noise_scale)
    }
  )
  if (bindingIsLocked("model_h", ns)) unlockBinding("model_h", ns)
  assign("model_h", model_h_anneal, envir = ns)

  src_file <- file.path(getNamespaceInfo(ns, "path"), "R", "training-phases.R")
  src <- readLines(src_file, warn = FALSE)
  start <- grep("^train_gen_hf <- function", src)
  end <- grep("^train_gen_f_engression <- function", src) - 1
  code <- src[start:end]
  ie <- grep("^  for \\(epoch in (seq_len\\(num_epochs\\)|1:num_epochs)\\) \\{", code)
  stopifnot(length(ie) == 1)
  code[ie] <- paste0(code[ie], "\n",
    "    gen_h$noise_scale <- max(0, 1 - epoch / (", frac, " * num_epochs))")
  code[1] <- sub("^train_gen_hf <- ", "", code[1])
  fn <- eval(parse(text = paste(code, collapse = "\n")), envir = ns)
  if (bindingIsLocked("train_gen_hf", ns)) unlockBinding("train_gen_hf", ns)
  assign("train_gen_hf", fn, envir = ns)

  cat("[anneal_inject] h noise annealed to 0 at", frac, "x num_epochs\n")
})
