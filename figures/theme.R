# Shared ggplot theme tweak for all paper figures (from experiments_pa/theme_noborder.R).
# theme_bw without the black panel frame (grey facet strips kept, no strip border).
# Sourced after ggplot2 so that every later theme_bw() call uses it.
theme_bw <- function(...) ggplot2::theme_bw(...) +
  ggplot2::theme(panel.border = ggplot2::element_blank(),
                 strip.background = ggplot2::element_rect(fill = "grey85", colour = NA))
