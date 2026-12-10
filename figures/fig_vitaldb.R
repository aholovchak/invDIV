################################################################################
# VitalDB figures of the paper: cvar_nmse.pdf and cvar_npinball.pdf.
#
# Run from the repository root:
#   Rscript figures/fig_vitaldb.R
#
# Input: subject-level metrics of the 10-fold subject-wise cross-validation in
#   <INVDIV_RESULTS>/vitaldb/div_engression/metrics_fold_*.csv  (DIV, engression)
#   <INVDIV_RESULTS>/vitaldb/invdiv/metrics_fold_*.csv          (invDIV)
#   <INVDIV_RESULTS>/vitaldb/ipp/metrics_fold_*.csv             (IPP)
# INVDIV_RESULTS defaults to results/ (stored paper results). To plot a new run,
# set INVDIV_RESULTS to its output root (e.g. output/full); a method without a
# folder there is read from results/.
# Set VITALDB_INCLUDE_IPP=0 to leave IPP out.
#
# Output (INVDIV_FIG_OUT, default figures/out/): cvar_nmse.pdf, cvar_npinball.pdf and the tables
# cvar_nmse_cv.csv, cvar_mse_cv.csv, cvar_normalized_pinball_loss.csv,
# summary_boxplot_cv_metrics.csv, summary_pinball_quantile_metrics.csv.
#
# For each method, the CVaR curve at level q is the mean of the subject-level
# losses above their empirical q-quantile (the worst ceiling((1 - q) n) subjects),
# with a normal 95% interval: mean +/- 1.96 sd / sqrt(k).
################################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})
source(file.path("figures", "theme.R"))

RESULTS_ROOT <- Sys.getenv("INVDIV_RESULTS", unset = "results")
INCLUDE_IPP <- Sys.getenv("VITALDB_INCLUDE_IPP", unset = "1") == "1"
OUT_DIR <- Sys.getenv("INVDIV_FIG_OUT", unset = file.path("figures", "out"))
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Folder of a method: in RESULTS_ROOT if present, else in the stored results/.
method_folder <- function(sub) {
  d <- file.path(RESULTS_ROOT, "vitaldb", sub)
  if (length(list.files(d, pattern = "^metrics_fold_.*\\.csv$")) == 0)
    d <- file.path("results", "vitaldb", sub)
  d
}

read_metrics <- function(sub, models) {
  d <- method_folder(sub)
  f <- list.files(d, pattern = "^metrics_fold_.*\\.csv$", full.names = TRUE)
  if (length(f) == 0) stop("No metrics_fold_*.csv in ", d)
  cat(sprintf("%-16s %2d fold file(s) from %s\n", paste(models, collapse = ","), length(f), d))
  bind_rows(lapply(f, read.csv)) %>% filter(model %in% models)
}

# ------------------------------------------------------------
# Colours and methods
# ------------------------------------------------------------

method_cols <- c("DIV" = "dodgerblue2", "Engression" = "#E31A1C",
                 "invDIV" = "green4", "IPP" = "#6A3D9A")
METHOD_CODES <- c("DIV", "engression", "invDIV", if (INCLUDE_IPP) "IPP")
METHOD_LABELS <- c("DIV", "Engression", "invDIV", if (INCLUDE_IPP) "IPP")
N_METHODS <- length(METHOD_CODES)

# ------------------------------------------------------------
# CVaR: mean of the losses above the q-quantile
# ------------------------------------------------------------

compute_cvar_curve <- function(x, quantiles = seq(0.95, 0.05, by = -0.05), z = 1.96) {
  x <- as.numeric(x)
  x <- x[is.finite(x) & !is.na(x)]
  if (length(x) == 0) return(data.frame())
  x_sorted <- sort(x, decreasing = TRUE)
  n <- length(x_sorted)
  bind_rows(lapply(quantiles, function(q) {
    k <- max(1L, ceiling((1 - q) * n))
    x_tail <- x_sorted[seq_len(k)]
    value <- mean(x_tail, na.rm = TRUE)
    sd_tail <- sd(x_tail, na.rm = TRUE)
    se_tail <- sd_tail / sqrt(k)
    ci_halfwidth <- ifelse(k > 1, z * se_tail, NA_real_)
    data.frame(quantile = q, tail_fraction = 1 - q, n_tail = k, value = value,
               sd_tail = sd_tail, se_tail = se_tail, ci_halfwidth = ci_halfwidth,
               ci_lower = value - ci_halfwidth, ci_upper = value + ci_halfwidth)
  }))
}
quantiles <- seq(0.95, 0.05, by = -0.05)

# ------------------------------------------------------------
# Subject-level metrics
# ------------------------------------------------------------

metrics <- bind_rows(
  read_metrics("div_engression", c("DIV", "engression")),
  read_metrics("invdiv", "invDIV"),
  if (INCLUDE_IPP) read_metrics("ipp", "IPP")
)

num_cols <- c("mse", "nmse", "pinball_10", "pinball_50", "pinball_90", "pinball_mean",
              "npinball_10", "npinball_50", "npinball_90", "npinball_mean")
metrics <- metrics %>%
  mutate(caseid = as.factor(caseid), model = as.character(model),
         across(all_of(num_cols), as.numeric)) %>%
  filter(model %in% METHOD_CODES, !is.na(mse), !is.na(nmse),
         is.finite(mse), is.finite(nmse)) %>%
  mutate(model = factor(model, levels = METHOD_CODES, labels = METHOD_LABELS))

# Keep subjects with results for all methods.
complete_cases <- metrics %>% distinct(caseid, model) %>% count(caseid) %>%
  filter(n == N_METHODS) %>% pull(caseid)
metrics_plot <- metrics %>% filter(caseid %in% complete_cases)
cat("Subjects with all", N_METHODS, "methods:", length(complete_cases), "\n")
print(table(metrics_plot$model))

summary_metrics <- metrics_plot %>%
  group_by(model) %>%
  summarise(
    n_subjects = n_distinct(caseid),
    mean_mse = mean(mse, na.rm = TRUE), median_mse = median(mse, na.rm = TRUE),
    sd_mse = sd(mse, na.rm = TRUE),
    q25_mse = quantile(mse, 0.25, na.rm = TRUE), q75_mse = quantile(mse, 0.75, na.rm = TRUE),
    mean_nmse = mean(nmse, na.rm = TRUE), median_nmse = median(nmse, na.rm = TRUE),
    sd_nmse = sd(nmse, na.rm = TRUE),
    q25_nmse = quantile(nmse, 0.25, na.rm = TRUE), q75_nmse = quantile(nmse, 0.75, na.rm = TRUE),
    .groups = "drop"
  )
write.csv(summary_metrics, file.path(OUT_DIR, "summary_boxplot_cv_metrics.csv"), row.names = FALSE)

# ------------------------------------------------------------
# CVaR of nMSE and MSE
# ------------------------------------------------------------

cvar_nmse <- metrics_plot %>% group_by(model) %>%
  group_modify(~ compute_cvar_curve(.x$nmse, quantiles = quantiles)) %>%
  ungroup() %>% mutate(metric = "nMSE")
cvar_mse <- metrics_plot %>% group_by(model) %>%
  group_modify(~ compute_cvar_curve(.x$mse, quantiles = quantiles)) %>%
  ungroup() %>% mutate(metric = "MSE")
write.csv(cvar_nmse, file.path(OUT_DIR, "cvar_nmse_cv.csv"), row.names = FALSE)
write.csv(cvar_mse, file.path(OUT_DIR, "cvar_mse_cv.csv"), row.names = FALSE)

x_axis <- scale_x_reverse(breaks = c(0.95, 0.75, 0.50, 0.25, 0.05), limits = c(0.95, 0.05),
                          labels = function(x) sub("0$", "", sprintf("%.2f", x)))

p_cvar_nmse <- ggplot(cvar_nmse, aes(x = quantile, y = value, color = model, group = model)) +
  geom_ribbon(aes(ymin = pmax(ci_lower, .Machine$double.eps), ymax = ci_upper,
                  fill = model, group = model), alpha = 0.15, color = NA) +
  geom_line(linewidth = 1.2, alpha = 0.95) +
  geom_point(size = 3.0, alpha = 0.95) +
  scale_color_manual(values = method_cols) +
  scale_fill_manual(values = method_cols) +
  x_axis +
  labs(x = "Quantile", y = "nMSE above quantile", color = "Method", fill = "Method") +
  theme_bw() +
  theme(legend.position = "top")

# ------------------------------------------------------------
# Normalised pinball loss (pinball loss / sd(Y) per subject)
# ------------------------------------------------------------

pinball_long <- bind_rows(
  metrics_plot %>% transmute(caseid, model, tau = 0.1, value = npinball_10),
  metrics_plot %>% transmute(caseid, model, tau = 0.5, value = npinball_50),
  metrics_plot %>% transmute(caseid, model, tau = 0.9, value = npinball_90)
) %>% filter(!is.na(value), is.finite(value), value > 0)

summary_pinball <- pinball_long %>%
  mutate(tau = factor(tau, levels = c(0.1, 0.5, 0.9),
                      labels = c("q = 0.1", "q = 0.5", "q = 0.9"))) %>%
  group_by(model, tau) %>%
  summarise(n_subjects = n_distinct(caseid),
            mean_npinball = mean(value, na.rm = TRUE),
            median_npinball = median(value, na.rm = TRUE),
            sd_npinball = sd(value, na.rm = TRUE),
            q25_npinball = quantile(value, 0.25, na.rm = TRUE),
            q75_npinball = quantile(value, 0.75, na.rm = TRUE),
            .groups = "drop")
write.csv(summary_pinball, file.path(OUT_DIR, "summary_pinball_quantile_metrics.csv"),
          row.names = FALSE)

cvar_pinball <- pinball_long %>% group_by(model, tau) %>%
  group_modify(~ compute_cvar_curve(.x$value, quantiles = quantiles)) %>%
  ungroup() %>%
  mutate(tau = factor(tau, levels = c(0.1, 0.5, 0.9), labels = c("0.1", "0.5", "0.9")))
write.csv(cvar_pinball, file.path(OUT_DIR, "cvar_normalized_pinball_loss.csv"), row.names = FALSE)

p_cvar_pinball <- ggplot(cvar_pinball, aes(x = quantile, y = value, color = model, group = model)) +
  geom_ribbon(aes(ymin = pmax(ci_lower, .Machine$double.eps), ymax = ci_upper,
                  fill = model, group = model), alpha = 0.15, color = NA) +
  geom_line(linewidth = 1.2, alpha = 0.95) +
  geom_point(size = 3.0, alpha = 0.95) +
  facet_wrap(~ tau, nrow = 1, scales = "free_y") +
  scale_color_manual(values = method_cols) +
  scale_fill_manual(values = method_cols) +
  x_axis +
  labs(x = "Quantile", y = "nPin above quantile", color = "Method", fill = "Method") +
  theme_bw() +
  theme(legend.position = "top")

ggsave(file.path(OUT_DIR, "cvar_nmse.pdf"), p_cvar_nmse, width = 8, height = 5)
ggsave(file.path(OUT_DIR, "cvar_npinball.pdf"), p_cvar_pinball, width = 9, height = 5.5)
cat("Figures written to", OUT_DIR, "\n")
