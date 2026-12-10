################################################################################
# Figures of (S1)-(S3).
#
# Main text:
#   s1_mse.pdf, s1_pinball.pdf                 (S1) MSE and pinball loss vs e
#   s2_mse_excess.pdf, s2_pinball_excess.pdf   (S2) excess risk over the
#                                              environment-wise reference
#   mlpq10_mse.pdf, mlpq10_pinball.pdf         (S3), invDIV with and without
#                                              the encoder for Z
# Appendix "Sensitivity to the masking probability" (invDIV only):
#   s1_*_alpha_v2.pdf, s2_*_alpha_v2.pdf, mlpq10_*_alpha_v2.pdf
#
# invDIV is shown at alpha = 0.01 in the main figures.
#
# Usage:  Rscript figures/fig_s1_s3.R
# Reads   $INVDIV_RESULTS/S1_S3/<S>/ (default results/, the paper results):
#           losses_baselines.csv   DIV, Engression, Causal
#           losses_hsic.csv        LinHSIC-X-pen, NNHSIC-X-pen (optional)
#           losses_invDIV_alpha<a>.csv, a in {0.001, 0.01, 0.1}
#           losses_invDIV_alpha0.01_noenc.csv   (S3, optional)
#           oracle_env_losses.csv  (S2)
#         With INVDIV_RESULTS=output/quick (or output/full) the figures are
#         drawn from new runs; missing methods or alphas are left out.
# Writes  figures/out/
################################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})
source("figures/plot_helpers_s1_s3.R")
source("figures/theme.R")   # theme_bw without panel border

RES <- file.path(Sys.getenv("INVDIV_RESULTS", unset = "results"), "S1_S3")
OUT <- Sys.getenv("INVDIV_FIG_OUT", unset = file.path("figures", "out"))
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

alphas <- c(0.001, 0.01, 0.1)
alpha_main <- 0.01
prefix <- c(S1 = "s1", S2 = "s2", S3 = "mlpq10")
hsic_lab <- "HSIC-X-pen"   # label of NNHSIC-X-pen in the paper
method_order <- c("DIV", "Engression", "invDIV", "LinHSIC-X-pen", hsic_lab, "Causal")

rd <- function(f) {
  if (!file.exists(f)) return(NULL)
  read.csv(f, check.names = FALSE) %>% mutate(tau = suppressWarnings(as.numeric(tau)))
}
inv_file <- function(S, a, tag = "") file.path(RES, S, sprintf("losses_invDIV_alpha%s%s.csv", format(a), tag))
relabel <- function(d) { if (!is.null(d)) names(d)[names(d) == "NNHSIC-X-pen"] <- hsic_lab; d }

# ---- (S1), (S3): main figures ---------------------------------------------------
main_figure <- function(S) {
  base <- rd(file.path(RES, S, "losses_baselines.csv"))
  inv <- rd(inv_file(S, alpha_main))
  if (is.null(inv)) { message(S, ": no invDIV results at alpha = ", alpha_main, "; skipped"); return(invisible()) }
  d <- if (is.null(base)) inv else full_join(base, inv, by = c("run", "i", "metric", "tau"))
  pal <- setNames(c25[seq_along(method_order)], method_order)
  mo <- method_order

  noenc <- rd(inv_file(S, alpha_main, "_noenc"))
  if (S == "S3" && !is.null(noenc)) {
    lab_enc <- "invDIV, encoder"; lab_noenc <- "invDIV, no encoder"
    d <- d %>% rename(!!lab_enc := invDIV) %>%
      left_join(noenc %>% rename(!!lab_noenc := invDIV), by = c("run", "i", "metric", "tau"))
    k <- which(mo == "invDIV")
    mo <- append(mo[-k], c(lab_enc, lab_noenc), after = k - 1)
    pal <- c(pal[names(pal) != "invDIV"], setNames(c(pal[["invDIV"]], "#9ACD32"), c(lab_enc, lab_noenc)))
  }

  tmp <- file.path(tempdir(), S); dir.create(tmp, showWarnings = FALSE)
  write.csv(d, file.path(tmp, "losses.csv"), row.names = FALSE)
  hs <- relabel(rd(file.path(RES, S, "losses_hsic.csv")))
  if (!is.null(hs)) write.csv(hs, file.path(tmp, "losses_hsic.csv"), row.names = FALSE)
  plot_losses_from_csv(tmp,
                       mse_pdf = file.path(OUT, paste0(prefix[[S]], "_mse.pdf")),
                       pinball_pdf = file.path(OUT, paste0(prefix[[S]], "_pinball.pdf")),
                       palette = pal, method_order = mo)
  message(S, ": main figures written to ", OUT)
}

# ---- (S2): excess risk over the environment-wise reference --------------------
s2_long <- function() {
  orc <- read.csv(file.path(RES, "S2", "oracle_env_losses.csv"))
  wide <- list(rd(file.path(RES, "S2", "losses_baselines.csv")),
               relabel(rd(file.path(RES, "S2", "losses_hsic.csv"))),
               rd(inv_file("S2", alpha_main)))
  wide <- Filter(Negate(is.null), wide)
  long <- bind_rows(lapply(wide, function(w)
    w %>% pivot_longer(-c(run, i, metric, tau), names_to = "Method", values_to = "Loss"))) %>%
    filter(!is.na(Loss)) %>%
    transmute(run, i, Metric = metric, Tau = tau, Method, Loss) %>%
    left_join(orc, by = c("i", "Metric", "Tau")) %>%
    mutate(ExcessRisk = Loss - OracleLoss)
  stopifnot(!anyNA(long$OracleLoss))
  long
}

main_figure_s2 <- function() {
  if (!file.exists(file.path(RES, "S2", "oracle_env_losses.csv"))) {
    message("S2: no oracle_env_losses.csv; skipped"); return(invisible())
  }
  long <- s2_long()
  tmp <- file.path(tempdir(), "S2"); dir.create(tmp, showWarnings = FALSE)
  write.csv(long, file.path(tmp, "excess_risk_by_run.csv"), row.names = FALSE)
  mean_ <- long %>% group_by(i, Metric, Tau, Method) %>%
    summarise(Loss = mean(Loss), OracleLoss = first(OracleLoss), ExcessRisk = mean(ExcessRisk),
              SDExcessRisk = sd(ExcessRisk), n_runs = n(), .groups = "drop")
  write.csv(mean_, file.path(tmp, "excess_risk_mean.csv"), row.names = FALSE)
  plot_excess_from_csv(tmp,
                       mse_pdf = file.path(OUT, "s2_mse_excess.pdf"),
                       pinball_pdf = file.path(OUT, "s2_pinball_excess.pdf"),
                       palette = c25, exclude_methods = "LinHSIC-X-pen",
                       method_order = method_order)
  message("S2: main figures written to ", OUT)
}

# ---- appendix: invDIV for several alpha ---------------------------------------
inv_green <- setNames(c25[seq_along(method_order)], method_order)[["invDIV"]]
alpha_cols <- c("0.001" = "#9ACD32", "0.01" = inv_green, "0.1" = "#00563F")

inv_alpha_long <- function(S) {
  d <- bind_rows(lapply(alphas, function(a) {
    x <- rd(inv_file(S, a))
    if (is.null(x)) return(NULL)
    x %>% transmute(run, i, metric, tau, AlphaLab = as.character(a), v = invDIV)
  }))
  if (nrow(d) == 0) return(NULL)
  if (S == "S2") {
    orc <- read.csv(file.path(RES, "S2", "oracle_env_losses.csv")) %>%
      rename(metric = Metric, tau = Tau)
    d <- d %>% left_join(orc, by = c("i", "metric", "tau")) %>% mutate(v = v - OracleLoss)
  }
  d
}

plot_inv_alpha <- function(d, facet, ylab, pdf, w, h) {
  keys <- c("i", "AlphaLab", if (facet) "tau")
  m <- d %>% group_by(across(all_of(keys))) %>% summarise(mu = mean(v), .groups = "drop")
  p <- ggplot() +
    geom_vline(xintercept = i_train, linetype = "dashed", color = "gray40", linewidth = 0.8) +
    # single runs: thin dashed
    geom_line(data = d, aes(i, v, colour = AlphaLab, group = interaction(AlphaLab, run)),
              linetype = "dashed", linewidth = 0.4, alpha = 0.35, show.legend = FALSE) +
    # mean over runs: solid
    geom_line(data = m, aes(i, mu, colour = AlphaLab), linewidth = 1.2) +
    geom_point(data = m, aes(i, mu, colour = AlphaLab), size = 2.2) +
    scale_colour_manual(values = alpha_cols, name = expression("invDIV " * alpha)) +
    labs(x = "e", y = ylab) + theme_bw() + theme(legend.position = "top")
  if (facet) p <- p + facet_wrap(~ tau, scales = "free_y")
  ggsave(pdf, p, width = w, height = h)
}

alpha_figures <- function(S) {
  d <- inv_alpha_long(S)
  if (is.null(d)) { message(S, ": no invDIV results; alpha figures skipped"); return(invisible()) }
  yl <- if (S == "S2") c("Excess MSE over oracle", "Excess pinball loss over oracle") else c("MSE", "Pinball loss")
  plot_inv_alpha(d %>% filter(metric == "MSE"), FALSE, yl[1],
                 file.path(OUT, paste0(prefix[[S]], "_mse_alpha_v2.pdf")), 8, 5)
  plot_inv_alpha(d %>% filter(metric == "Pinball", tau %in% c(0.1, 0.5, 0.9)), TRUE, yl[2],
                 file.path(OUT, paste0(prefix[[S]], "_pinball_alpha_v2.pdf")), 9, 5.5)
  message(S, ": alpha figures written to ", OUT)
}

for (S in c("S1", "S3")) if (dir.exists(file.path(RES, S))) main_figure(S)
if (dir.exists(file.path(RES, "S2"))) main_figure_s2()
for (S in c("S1", "S2", "S3")) if (dir.exists(file.path(RES, S))) alpha_figures(S)
