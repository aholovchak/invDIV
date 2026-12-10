################################################################################
# (S4) Sigmoid benchmark: paper figures.
#
#   s4_mean.pdf          MSE of the estimated interventional mean against f0,
#                        DIV / Engression / invDIV (alpha = S4_MAIN_ALPHA) /
#                        HSIC-X-pen, 40 runs per sample size.
#   s4_quantile.pdf      MSE of the estimated interventional tau-quantiles,
#                        tau in {0.1, 0.5, 0.9}, DIV / Engression / invDIV.
#   s4_mean_alpha.pdf    as s4_mean.pdf, invDIV only, alpha in {0.001, 0.01, 0.1}.
#   s4_quantile_alpha.pdf  as s4_quantile.pdf, invDIV only, same alphas.
# The summary tables behind the boxplots are written next to the figures.
#
# Input (under INVDIV_RESULTS, default results/):
#   S4/baselines/run_metrics/metrics_{DIV,engression}_n<n>_run<r>.csv
#   S4/invDIV_alpha<alpha>/run_metrics/metrics_invDIV_n<n>_run<r>.csv
#   S4/hsic_sigmoid_results.csv
# Missing methods or alphas are left out of the figures with a message.
#
# Usage (from the repository root):
#   Rscript figures/fig_s4.R                               # stored paper results
#   INVDIV_RESULTS=output/quick Rscript figures/fig_s4.R   # new quick-mode results
# Output: figures/out/ (or FIG_OUT).
################################################################################

suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(ggplot2) })

RESULTS_ROOT <- Sys.getenv("INVDIV_RESULTS", unset = "results")
fig_out <- Sys.getenv("FIG_OUT", unset = file.path("figures", "out"))
dir.create(fig_out, showWarnings = FALSE, recursive = TRUE)
s4_dir <- file.path(RESULTS_ROOT, "S4")
main_alpha <- Sys.getenv("S4_MAIN_ALPHA", unset = "0.01")
alphas <- c("0.001", "0.01", "0.1")
W <- 537 / 72; H <- 426 / 72   # figure size in inches, as in the paper
JITTER_SEED <- 1               # the jitter of the points is random

c25 <- c("dodgerblue2", "#E31A1C", "green4", "#6A3D9A", "#FF7F00", "black", "gold1")
METHOD_COLORS <- c("DIV" = c25[1], "Engression" = c25[2], "invDIV" = c25[3],
                   "HSIC-X-pen" = c25[5], "HSIC-X" = c25[6])
method_order_mean <- c("DIV", "Engression", "invDIV", "HSIC-X-pen", "HSIC-X")
method_order_q <- c("DIV", "Engression", "invDIV")
include_hsic_methods <- c("HSIC-X-pen")
alpha_cols <- c("0.001" = "#9ACD32", "0.01" = "green4", "0.1" = "#00563F")

y_mean <- expression(paste(MSE(hat(E)^{"do(X)"}, E^{"do(X)"}), ", log10 scale"))
y_q <- expression(paste(MSE(hat(Q)[tau]^{do(X)}, Q[tau]^{do(X)}), ", log10 scale"))

# ---- reading ------------------------------------------------------------------

read_metrics <- function(dir, pattern = "^metrics_.*\\.csv$") {
  f <- list.files(dir, pattern = pattern, full.names = TRUE)
  if (length(f) == 0) return(NULL)
  bind_rows(lapply(f, function(x) {
    d <- read.csv(x, stringsAsFactors = FALSE)
    d[, intersect(names(d), c("method", "n_train", "run", "mse_mean",
                              "mse_q10", "mse_q50", "mse_q90")), drop = FALSE]
  }))
}

clean <- function(d) {
  d %>%
    mutate(method = recode(as.character(method), "engression" = "Engression"),
           n_train = as.integer(n_train), run = as.integer(run)) %>%
    distinct(method, n_train, run, .keep_all = TRUE) %>%
    arrange(method, n_train, run)
}

baselines <- read_metrics(file.path(s4_dir, "baselines", "run_metrics"),
                          "^metrics_(DIV|engression)_.*\\.csv$")
if (is.null(baselines)) message("No DIV / engression results in ", s4_dir)

inv_alpha <- bind_rows(lapply(alphas, function(a) {
  d <- read_metrics(file.path(s4_dir, paste0("invDIV_alpha", a), "run_metrics"),
                    "^metrics_invDIV_.*\\.csv$")
  if (is.null(d)) { message("No invDIV results for alpha = ", a); return(NULL) }
  mutate(d, alpha = a)
}))

inv_main <- if (nrow(inv_alpha) > 0) filter(inv_alpha, alpha == main_alpha) %>% select(-alpha)
base_results <- bind_rows(baselines, inv_main)
if (nrow(base_results) > 0) base_results <- clean(base_results)

hsic_file <- file.path(s4_dir, "hsic_sigmoid_results.csv")
hsic_results <- if (file.exists(hsic_file)) {
  read.csv(hsic_file) %>%
    transmute(method = as.character(method), n_train = as.integer(n_train),
              run = as.integer(run), mse_mean = as.numeric(mse)) %>%
    filter(method %in% include_hsic_methods)
} else {
  message("No HSIC-X results: ", hsic_file)
  NULL
}

# ---- plotting helpers ---------------------------------------------------------

box_layers <- list(
  geom_boxplot(position = position_dodge(width = 0.8), width = 0.65, alpha = 0.55,
               outlier.shape = NA),
  geom_point(position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.8),
             alpha = 0.75, size = 1.8),
  scale_y_log10(),
  theme_minimal(base_size = 13),
  theme(legend.position = "top", panel.grid.minor = element_blank())
)

to_long_q <- function(d, group) {
  d %>%
    select(all_of(group), n_train, run, mse_q10, mse_q50, mse_q90) %>%
    pivot_longer(starts_with("mse_q"), names_to = "quantile", values_to = "mse_quantile") %>%
    filter(!is.na(mse_quantile), mse_quantile > 0) %>%
    mutate(quantile = factor(quantile, levels = c("mse_q10", "mse_q50", "mse_q90"),
                             labels = c("tau == 0.1", "tau == 0.5", "tau == 0.9")),
           n_train_f = factor(n_train, levels = sort(unique(n_train))))
}

summarise_mse <- function(d, value, ...) {
  d %>% group_by(...) %>%
    summarise(mean_mse = mean({{ value }}), median_mse = median({{ value }}),
              sd_mse = sd({{ value }}),
              q25_mse = quantile({{ value }}, 0.25), q75_mse = quantile({{ value }}, 0.75),
              min_mse = min({{ value }}), max_mse = max({{ value }}),
              n_runs = n(), .groups = "drop")
}

save_plot <- function(p, name) {
  set.seed(JITTER_SEED)
  ggsave(file.path(fig_out, name), p, width = W, height = H)
  message("written ", file.path(fig_out, name))
}

# ---- main figures -------------------------------------------------------------

mean_results <- bind_rows(
  if (nrow(base_results) > 0) select(base_results, method, n_train, run, mse_mean),
  hsic_results
)

if (nrow(mean_results) > 0) {
  mean_results <- mean_results %>%
    filter(!is.na(mse_mean), mse_mean > 0) %>%
    mutate(method = factor(method, levels = method_order_mean),
           n_train_f = factor(n_train, levels = sort(unique(n_train))))
  write.csv(summarise_mse(mean_results, mse_mean, method, n_train),
            file.path(fig_out, "s4_mean_summary.csv"), row.names = FALSE)
  present <- levels(droplevels(mean_results$method))
  p_mean <- ggplot(mean_results, aes(n_train_f, mse_mean, fill = method, color = method)) +
    box_layers +
    labs(title = "", x = "Sample size", y = y_mean, fill = "Method", color = "Method") +
    scale_fill_manual(values = METHOD_COLORS[present], drop = FALSE) +
    scale_color_manual(values = METHOD_COLORS[present], drop = FALSE)
  save_plot(p_mean, "s4_mean.pdf")
} else message("Nothing to plot for s4_mean.pdf")

if (nrow(base_results) > 0) {
  q_results <- to_long_q(base_results, "method") %>%
    mutate(method = factor(method, levels = method_order_q))
  write.csv(summarise_mse(q_results, mse_quantile, method, n_train, quantile),
            file.path(fig_out, "s4_quantile_summary.csv"), row.names = FALSE)
  present <- levels(droplevels(q_results$method))
  p_q <- ggplot(q_results, aes(n_train_f, mse_quantile, fill = method, color = method)) +
    box_layers +
    facet_wrap(~ quantile, nrow = 1, scales = "free_y", labeller = label_parsed) +
    labs(title = "", x = "Sample size", y = y_q, fill = "Method", color = "Method") +
    scale_fill_manual(values = METHOD_COLORS[present], drop = FALSE) +
    scale_color_manual(values = METHOD_COLORS[present], drop = FALSE)
  save_plot(p_q, "s4_quantile.pdf")
} else message("Nothing to plot for s4_quantile.pdf")

# ---- alpha supplement: invDIV only --------------------------------------------

if (nrow(inv_alpha) > 0) {
  a_present <- alphas[alphas %in% inv_alpha$alpha]
  inv <- inv_alpha %>%
    mutate(alpha = factor(alpha, levels = a_present),
           n_train_f = factor(n_train, levels = sort(unique(n_train))))
  alpha_scales <- list(
    scale_fill_manual(values = alpha_cols[a_present], name = expression("invDIV " * alpha)),
    scale_color_manual(values = alpha_cols[a_present], name = expression("invDIV " * alpha))
  )
  write.csv(summarise_mse(inv, mse_mean, alpha, n_train),
            file.path(fig_out, "s4_mean_alpha_summary.csv"), row.names = FALSE)
  p_mean_a <- ggplot(inv, aes(n_train_f, mse_mean, fill = alpha, color = alpha)) +
    box_layers + alpha_scales + labs(x = "Sample size", y = y_mean)
  save_plot(p_mean_a, "s4_mean_alpha.pdf")

  q_long <- to_long_q(inv, "alpha")
  p_q_a <- ggplot(q_long, aes(n_train_f, mse_quantile, fill = alpha, color = alpha)) +
    box_layers + alpha_scales +
    facet_wrap(~ quantile, nrow = 1, scales = "free_y", labeller = label_parsed) +
    labs(x = "Sample size", y = y_q)
  save_plot(p_q_a, "s4_quantile_alpha.pdf")
} else message("No invDIV results: alpha supplement skipped")
