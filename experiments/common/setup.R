################################################################################
# Common setup for all experiment scripts.
#
# Run every script from the repository root, e.g.
#   Rscript experiments/S1_S3/run_invdiv.R S1
#
# Environment variables (all optional):
#   INVDIV_QUICK=1      small-scale check mode (few runs, few epochs, small n)
#   INVDIV_OUTPUT       where new results are written
#                       (default output/quick or output/full)
#   INVDIV_DATA         folder with the VitalDB .npy files (default data/vitaldb)
#   INVDIV_DEVICE       torch device for invDIV: cpu | cuda | mps
#                       (default: cuda if available, else mps, else cpu)
#   INVDIV_RESULTS      results read by the figure scripts
#                       (default results/, the stored results of the paper)
################################################################################

suppressPackageStartupMessages({
  library(torch)
})

if (!file.exists(file.path("invDIV", "DESCRIPTION"))) {
  stop("Run the scripts from the repository root (the folder that contains invDIV/).",
       call. = FALSE)
}

REPO_ROOT <- normalizePath(".")
QUICK <- identical(Sys.getenv("INVDIV_QUICK", unset = "0"), "1")
OUTPUT_ROOT <- Sys.getenv("INVDIV_OUTPUT",
                          unset = file.path("output", if (QUICK) "quick" else "full"))
DATA_ROOT <- Sys.getenv("INVDIV_DATA", unset = file.path("data", "vitaldb"))
RESULTS_ROOT <- Sys.getenv("INVDIV_RESULTS", unset = "results")

if (nzchar(Sys.getenv("INVDIV_DEVICE"))) {
  options(invDIV.device = Sys.getenv("INVDIV_DEVICE"))
}

out_dir <- function(...) {
  d <- file.path(OUTPUT_ROOT, ...)
  dir.create(d, showWarnings = FALSE, recursive = TRUE)
  d
}

# ---- packages ---------------------------------------------------------------

# The invDIV package of this repository (method code).
load_invdiv <- function() {
  if (!requireNamespace("pkgload", quietly = TRUE)) stop("Package 'pkgload' is required.")
  suppressMessages(pkgload::load_all(file.path(REPO_ROOT, "invDIV"), quiet = TRUE,
                                     export_all = FALSE))
  invisible(TRUE)
}

# DIV baseline (vendored DistributionIV variants). variant: "MLP" | "CNN".
load_div <- function(variant = "MLP") {
  suppressMessages(pkgload::load_all(file.path(REPO_ROOT, "baselines",
                                               paste0("DistributionIV_", variant)),
                                     quiet = TRUE, export_all = FALSE))
  invisible(TRUE)
}

# ---- losses -----------------------------------------------------------------

mse_loss <- function(y, yhat) mean((y - yhat)^2)

pinball_loss <- function(y, q, tau) {
  u <- y - q
  mean((tau - (u < 0)) * u)
}

# ---- bookkeeping ------------------------------------------------------------

# Write settings and session information next to the results.
write_run_info <- function(dir, settings) {
  dir.create(dir, showWarnings = FALSE, recursive = TRUE)
  lines <- c(
    paste("time:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
    paste("quick mode:", QUICK),
    paste0(names(settings), ": ",
           vapply(settings, function(v) paste(format(v), collapse = ", "), "")),
    "",
    capture.output(sessionInfo())
  )
  writeLines(lines, file.path(dir, "run_info.txt"))
}
