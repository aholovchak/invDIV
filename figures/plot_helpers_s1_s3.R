################################################################################
# Plotting functions for the (S1)-(S3) figures, copied unchanged from the
# original scripts: plot_losses_from_csv() from main_experiment.R and
# plot_excess_from_csv() from excess_risk.R. Used by figures/fig_s1_s3.R.
################################################################################

i_train <- 1   # training environment, used as a global by the functions below

c25 <- c(
  "dodgerblue2", "#E31A1C", # red
  "green4",
  "#6A3D9A", # purple
  "#FF7F00", # orange
  "black", "gold1",
  "maroon", "orchid1", "deeppink1", "blue1", "steelblue4",
  "darkturquoise", "green1", "yellow4", "yellow3",
  "brown"
)

plot_losses_from_csv <- function(exp_dir,
                                 mse_pdf = file.path(exp_dir, "plot_mse.pdf"),
                                 pinball_pdf = file.path(exp_dir, "plot_pinball.pdf"),
                                 palette = NULL,
                                 taus = c(0.1, 0.5, 0.9),
                                 method_order = c(
                                   "DIV",
                                   "Engression",
                                   "invDIV",
                                   "NNHSIC-X-pen",
                                   "Causal"
                                 ),
                                 exclude_methods = c("LinHSIC-X-pen")) {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(tidyr)
    library(ggplot2)
  })
  
  read_losses_long <- function(path) {
    dat <- read.csv(path, check.names = FALSE)
    
    if (all(c("Method", "Loss") %in% names(dat))) {
      return(dat %>%
               mutate(
                 Method = as.character(Method),
                 Loss = as.numeric(Loss)
               ))
    }
    
    id_cols <- c("run", "i", "metric", "tau")
    id_cols <- id_cols[id_cols %in% names(dat)]
    method_cols <- setdiff(names(dat), id_cols)
    
    dat %>%
      pivot_longer(
        cols = all_of(method_cols),
        names_to = "Method",
        values_to = "Loss"
      ) %>%
      mutate(
        Method = as.character(Method),
        Loss = as.numeric(Loss)
      )
  }
  
  loss_files <- file.path(exp_dir, c("losses.csv", "losses_hsic.csv"))
  loss_files <- loss_files[file.exists(loss_files)]
  
  if (length(loss_files) == 0) {
    stop("No losses.csv or losses_hsic.csv found in: ", exp_dir)
  }
  
  loss_long <- bind_rows(lapply(loss_files, read_losses_long)) %>%
    mutate(
      run = as.integer(run),
      i = as.numeric(i),
      metric = as.character(metric),
      tau = suppressWarnings(as.numeric(tau)),
      Method = as.character(Method),
      Loss = as.numeric(Loss)
    ) %>%
    filter(
      !is.na(Loss),
      !Method %in% exclude_methods
    )
  
  methods_present <- unique(as.character(loss_long$Method))
  methods_all <- method_order[method_order %in% methods_present]
  extra_methods <- setdiff(sort(methods_present), methods_all)
  methods_all <- c(methods_all, extra_methods)
  
  loss_long$Method <- factor(loss_long$Method, levels = methods_all)
  
  pal <- NULL
  
  if (!is.null(palette)) {
    if (is.null(names(palette))) {
      if (length(palette) < length(method_order)) {
        stop(
          "palette has fewer colors (", length(palette),
          ") than method_order (", length(method_order), ")."
        )
      }
      
      pal_full <- setNames(palette[seq_along(method_order)], method_order)
      pal <- pal_full[intersect(names(pal_full), methods_all)]
      
    } else {
      missing_cols <- setdiff(methods_all, names(palette))
      
      if (length(missing_cols) > 0) {
        stop(
          "Named palette is missing colors for: ",
          paste(missing_cols, collapse = ", ")
        )
      }
      
      pal <- palette[methods_all]
    }
  }
  
  # ---------------- MSE ----------------
  dat_mse_runs <- loss_long %>%
    filter(metric == "MSE") %>%
    group_by(i, Method, run) %>%
    summarise(Loss = mean(Loss, na.rm = TRUE), .groups = "drop")
  
  dat_mse_mean <- loss_long %>%
    filter(metric == "MSE") %>%
    group_by(i, Method) %>%
    summarise(Loss = mean(Loss, na.rm = TRUE), .groups = "drop")
  
  p_mse <- ggplot() +
    geom_line(
      data = dat_mse_runs,
      aes(
        x = i,
        y = Loss,
        color = Method,
        group = interaction(Method, run)
      ),
      linewidth = 0.6,
      alpha = 0.25,
      show.legend = FALSE,
      linetype = "dashed"
    ) +
    geom_vline(
      xintercept = i_train,
      linetype = "dashed",
      color = "gray40",
      linewidth = 0.8
    ) +
    geom_line(
      data = dat_mse_mean,
      aes(
        x = i,
        y = Loss,
        color = Method,
        group = Method
      ),
      linewidth = 1.2,
      alpha = 0.95,
      linetype = "dashed"
    ) +
    geom_point(
      data = dat_mse_mean,
      aes(x = i, y = Loss, color = Method),
      size = 3.0,
      alpha = 0.95
    ) +
    labs(x = "e", y = "MSE", color = "Method") +
    theme_bw() +
    theme(legend.position = "top")
  
  if (!is.null(pal)) {
    methods_mse_present <- unique(as.character(dat_mse_mean$Method))
    methods_mse_present <- methods_all[methods_all %in% methods_mse_present]
    
    p_mse <- p_mse +
      scale_color_manual(
        values = pal[methods_mse_present],
        breaks = methods_mse_present,
        limits = methods_mse_present
      )
  }
  
  ggsave(mse_pdf, p_mse, width = 8, height = 5)
  
  # ---------------- Pinball ----------------
  dat_q_runs <- loss_long %>%
    filter(metric == "Pinball", tau %in% taus) %>%
    group_by(i, tau, Method, run) %>%
    summarise(Loss = mean(Loss, na.rm = TRUE), .groups = "drop")
  
  dat_q_mean <- loss_long %>%
    filter(metric == "Pinball", tau %in% taus) %>%
    group_by(i, tau, Method) %>%
    summarise(Loss = mean(Loss, na.rm = TRUE), .groups = "drop")
  
  p_q <- ggplot() +
    geom_line(
      data = dat_q_runs,
      aes(
        x = i,
        y = Loss,
        color = Method,
        group = interaction(Method, run)
      ),
      linewidth = 0.6,
      alpha = 0.25,
      show.legend = FALSE,
      linetype = "dashed"
    ) +
    geom_vline(
      xintercept = i_train,
      linetype = "dashed",
      color = "gray40",
      linewidth = 0.8
    ) +
    geom_line(
      data = dat_q_mean,
      aes(
        x = i,
        y = Loss,
        color = Method,
        group = Method
      ),
      linewidth = 1.2,
      alpha = 0.95,
      linetype = "dashed"
    ) +
    geom_point(
      data = dat_q_mean,
      aes(x = i, y = Loss, color = Method),
      size = 3.0,
      alpha = 0.95
    ) +
    facet_wrap(~ tau, scales = "free_y") +
    labs(x = "e", y = "Pinball loss", color = "Method") +
    theme_bw() +
    theme(legend.position = "top")
  
  if (!is.null(pal)) {
    methods_q_present <- unique(as.character(dat_q_mean$Method))
    methods_q_present <- methods_all[methods_all %in% methods_q_present]
    
    p_q <- p_q +
      scale_color_manual(
        values = pal[methods_q_present],
        breaks = methods_q_present,
        limits = methods_q_present
      )
  }
  
  ggsave(pinball_pdf, p_q, width = 9, height = 5.5)
  
  invisible(list(
    p_mse = p_mse,
    p_pinball = p_q,
    loss_long = loss_long
  ))
}

plot_excess_from_csv <- function(
    exp_dir,
    excess_run_csv  = file.path(exp_dir, "excess_risk_by_run.csv"),
    excess_mean_csv = file.path(exp_dir, "excess_risk_mean.csv"),
    mse_pdf         = file.path(exp_dir, "plot_excess_mse.pdf"),
    pinball_pdf     = file.path(exp_dir, "plot_excess_pinball.pdf"),
    palette = NULL,
    taus = c(0.1, 0.5, 0.9),
    i_train = 1,
    method_order = c(
      "DIV",
      "Engression",
      "invDIV",
      "NNHSIC-X-pen",
      "Causal"
    ),
    exclude_methods = c("LinHSIC-X-pen")
) {
  
  suppressPackageStartupMessages({
    library(dplyr)
    library(tidyr)
    library(ggplot2)
  })
  
  if (!file.exists(excess_run_csv)) {
    stop("Run-level excess risk file not found: ", excess_run_csv)
  }
  
  excess_run <- read.csv(excess_run_csv, check.names = FALSE)
  
  if (file.exists(excess_mean_csv)) {
    excess_mean <- read.csv(excess_mean_csv, check.names = FALSE)
  } else {
    excess_mean <- excess_run %>%
      group_by(i, Metric, Tau, Method) %>%
      summarise(
        Loss = mean(Loss, na.rm = TRUE),
        OracleLoss = mean(OracleLoss, na.rm = TRUE),
        ExcessRisk = mean(ExcessRisk, na.rm = TRUE),
        SDExcessRisk = sd(ExcessRisk, na.rm = TRUE),
        n_runs = n_distinct(run),
        .groups = "drop"
      )
  }
  
  if (!"Tau" %in% names(excess_run) && "tau" %in% names(excess_run)) {
    excess_run <- excess_run %>% mutate(Tau = tau)
  }
  if (!"Tau" %in% names(excess_mean) && "tau" %in% names(excess_mean)) {
    excess_mean <- excess_mean %>% mutate(Tau = tau)
  }
  
  # exclude methods
  excess_run  <- excess_run  %>% filter(!Method %in% exclude_methods)
  excess_mean <- excess_mean %>% filter(!Method %in% exclude_methods)
  
  methods_present <- unique(c(as.character(excess_run$Method), as.character(excess_mean$Method)))
  methods_all <- method_order[method_order %in% methods_present]
  extra_methods <- setdiff(sort(methods_present), methods_all)
  methods_all <- c(methods_all, extra_methods)
  
  excess_run$Method  <- factor(excess_run$Method,  levels = methods_all)
  excess_mean$Method <- factor(excess_mean$Method, levels = methods_all)
  
  pal <- NULL
  if (!is.null(palette)) {
    if (is.null(names(palette))) {
      if (length(palette) < length(method_order)) {
        stop("palette has fewer colors (", length(palette),
             ") than method_order (", length(method_order), ").")
      }
      pal_full <- setNames(palette[seq_along(method_order)], method_order)
      if (length(extra_methods) > 0) {
        warning("Extra methods found not in method_order: ",
                paste(extra_methods, collapse = ", "))
      }
      pal <- pal_full[intersect(names(pal_full), methods_all)]
    } else {
      missing_cols <- setdiff(methods_all, names(palette))
      if (length(missing_cols) > 0) {
        stop("Named palette is missing colors for: ", paste(missing_cols, collapse = ", "))
      }
      pal <- palette[methods_all]
    }
  }
  
  # ---------------- MSE ----------------
  dat_mse_runs <- excess_run %>%
    filter(Metric == "MSE") %>%
    group_by(i, Method, run) %>%
    summarise(ExcessRisk = mean(ExcessRisk, na.rm = TRUE), .groups = "drop")
  
  dat_mse_mean <- excess_mean %>%
    filter(Metric == "MSE") %>%
    group_by(i, Method) %>%
    summarise(ExcessRisk = mean(ExcessRisk, na.rm = TRUE), .groups = "drop")
  
  p_mse <- ggplot() +
    geom_line(
      data = dat_mse_runs,
      aes(x = i, y = ExcessRisk, color = Method,
          group = interaction(Method, run)),
      linewidth = 0.6, alpha = 0.25, show.legend = FALSE,
      linetype = "dashed"
    ) +
    geom_vline(xintercept = i_train, linetype = "dashed",
               color = "gray40", linewidth = 0.8) +
    geom_line(
      data = dat_mse_mean,
      aes(x = i, y = ExcessRisk, color = Method, group = Method),
      linewidth = 1.2, alpha = 0.95,
      linetype = "dashed"
    ) +
    geom_point(
      data = dat_mse_mean,
      aes(x = i, y = ExcessRisk, color = Method),
      size = 3.0, alpha = 0.95
    ) +
    labs(x = "e", y = "Excess MSE over oracle", color = "Method") +
    theme_bw() +
    theme(legend.position = "top")
  
  if (!is.null(pal)) {
    methods_mse_present <- unique(as.character(dat_mse_mean$Method))
    methods_mse_present <- methods_all[methods_all %in% methods_mse_present]
    p_mse <- p_mse + scale_color_manual(
      values = pal[methods_mse_present],
      breaks = methods_mse_present,
      limits = methods_mse_present
    )
  }
  
  ggsave(mse_pdf, p_mse, width = 8, height = 5)
  
  # ---------------- Pinball ----------------
  dat_q_runs <- excess_run %>%
    filter(Metric == "Pinball", Tau %in% taus) %>%
    group_by(i, Tau, Method, run) %>%
    summarise(ExcessRisk = mean(ExcessRisk, na.rm = TRUE), .groups = "drop")
  
  dat_q_mean <- excess_mean %>%
    filter(Metric == "Pinball", Tau %in% taus) %>%
    group_by(i, Tau, Method) %>%
    summarise(ExcessRisk = mean(ExcessRisk, na.rm = TRUE), .groups = "drop")
  
  methods_q_present <- dat_q_mean %>%
    group_by(Method) %>%
    summarise(all_na = all(is.na(ExcessRisk)), .groups = "drop") %>%
    filter(!all_na) %>%
    pull(Method) %>%
    as.character()
  
  dat_q_runs <- dat_q_runs %>%
    filter(Method %in% methods_q_present)
  
  dat_q_mean <- dat_q_mean %>%
    filter(Method %in% methods_q_present)
  
  p_q <- ggplot() +
    geom_line(
      data = dat_q_runs,
      aes(x = i, y = ExcessRisk, color = Method,
          group = interaction(Method, run)),
      linewidth = 0.6, alpha = 0.25, show.legend = FALSE,
      linetype = "dashed"
    ) +
    geom_vline(xintercept = i_train, linetype = "dashed",
               color = "gray40", linewidth = 0.8) +
    geom_line(
      data = dat_q_mean,
      aes(x = i, y = ExcessRisk, color = Method, group = Method),
      linewidth = 1.2, alpha = 0.95,
      linetype = "dashed"
    ) +
    geom_point(
      data = dat_q_mean,
      aes(x = i, y = ExcessRisk, color = Method),
      size = 3.0, alpha = 0.95
    ) +
    facet_wrap(~ Tau, scales = "free_y") +
    labs(x = "e", y = "Excess pinball loss over oracle", color = "Method") +
    theme_bw() +
    theme(legend.position = "top")
  
  if (!is.null(pal)) {
    methods_q_present <- methods_all[methods_all %in% methods_q_present]
    p_q <- p_q + scale_color_manual(
      values = pal[methods_q_present],
      breaks = methods_q_present,
      limits = methods_q_present
    )
  }
  
  ggsave(pinball_pdf, p_q, width = 9, height = 5.5)
  
  invisible(list(
    p_mse = p_mse,
    p_pinball = p_q,
    excess_run = excess_run,
    excess_mean = excess_mean
  ))
}
