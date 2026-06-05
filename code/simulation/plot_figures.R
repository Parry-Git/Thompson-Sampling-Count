#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(cowplot)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit) == 0) return(default)
  sub(paste0("^--", name, "="), "", hit[[1]])
}

script_dir <- tryCatch({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg)))
  else getwd()
}, error = function(e) getwd())
repo_root <- normalizePath(file.path(script_dir, "..", ".."))

input_dir <- get_arg("input", file.path(repo_root, "output", "simulation"))
output_dir <- get_arg("output", input_dir)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

linetype_map <- c(
  "TS-Poisson"      = "solid",
  "TS-NB"           = "twodash",
  "TS-ZIP"          = "dotted",
  "TS-ZINB"         = "dotdash",
  "Linear TS (log)" = "dashed"
)
color_map <- c(
  "TS-Poisson"      = "gray10",
  "TS-NB"           = "gray60",
  "TS-ZIP"          = "gray80",
  "TS-ZINB"         = "gray40",
  "Linear TS (log)" = "gray20"
)

plot_regret_panel <- function(data, title, max_y, y_step) {
  ggplot(data, aes(x = t, y = cumulative_regret,
                   linetype = algorithm, color = algorithm)) +
    geom_line(linewidth = 0.8) +
    xlab("t") + ylab("Regret") +
    scale_linetype_manual(values = linetype_map) +
    scale_color_manual(values = color_map) +
    scale_y_continuous(breaks = seq(0, max_y, by = y_step)) +
    coord_cartesian(clip = "on", ylim = c(0, max_y)) +
    theme_minimal() +
    theme(
      legend.position = "none",
      axis.title = element_text(size = 14),
      axis.text = element_text(size = 14),
      panel.grid = element_blank(),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.6)
    ) +
    ggtitle(title)
}

read_setting <- function(setting_id, label) {
  f <- file.path(input_dir, sprintf("setting_%02d_%s_summary.csv", setting_id, label))
  if (!file.exists(f)) {
    message("File not found: ", f)
    return(NULL)
  }
  read.csv(f, stringsAsFactors = FALSE)
}

make_shared_legend <- function(data) {
  lp <- ggplot(data, aes(x = t, y = cumulative_regret,
                          linetype = algorithm, color = algorithm)) +
    geom_line(linewidth = 0.8) +
    scale_linetype_manual(values = linetype_map) +
    scale_color_manual(values = color_map) +
    theme(legend.position = "bottom",
          legend.key.width = unit(1, "cm"),
          legend.title = element_text(size = 12),
          legend.text = element_text(size = 12))
  get_legend(lp)
}

# --- Figure 2: Settings 1-4 (OP, no zero-inflation) ---
generate_figure2 <- function() {
  d1 <- read_setting(1, "Poisson")
  d2 <- read_setting(2, "OP_low")
  d3 <- read_setting(3, "OP_moderate")
  d4 <- read_setting(4, "OP_high")
  if (is.null(d1)) { message("Skipping Figure 2"); return(invisible()) }

  p1 <- plot_regret_panel(d1, "No overdispersion", 120, 20)
  p2 <- plot_regret_panel(d2, "Low overdispersion", 120, 20)
  p3 <- plot_regret_panel(d3, "Moderate overdispersion", 300, 50)
  p4 <- plot_regret_panel(d4, "High overdispersion", 400, 50)

  fig <- (p1 + p2) / (p3 + p4) +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom",
          legend.key.width = unit(1, "cm"),
          legend.title = element_text(size = 12),
          legend.text = element_text(size = 12))

  ggsave(file.path(output_dir, "figure2_OP.pdf"), fig,
         width = 8, height = 8, dpi = 300)
  message("Saved figure2_OP.pdf")
}

# --- Figure 3: Settings 5-8 (ZIOP, with zero-inflation) ---
generate_figure3 <- function() {
  d5 <- read_setting(5, "ZIP")
  d6 <- read_setting(6, "ZIOP_low")
  d7 <- read_setting(7, "ZIOP_moderate")
  d8 <- read_setting(8, "ZIOP_high")
  if (is.null(d5)) { message("Skipping Figure 3"); return(invisible()) }

  p1 <- plot_regret_panel(d5, "No overdispersion", 140, 20)
  p2 <- plot_regret_panel(d6, "Low overdispersion", 140, 20)
  p3 <- plot_regret_panel(d7, "Moderate overdispersion", 300, 50)
  p4 <- plot_regret_panel(d8, "High overdispersion", 400, 50)

  fig <- (p1 + p2) / (p3 + p4) +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom",
          legend.key.width = unit(1, "cm"),
          legend.title = element_text(size = 12),
          legend.text = element_text(size = 12))

  ggsave(file.path(output_dir, "figure3_ZIOP.pdf"), fig,
         width = 8, height = 8, dpi = 300)
  message("Saved figure3_ZIOP.pdf")
}

# --- Figure 4: Laplace vs MCMC comparison (Setting 7) ---
generate_figure4 <- function() {
  mcmc_dir <- get_arg("mcmc_input", file.path(repo_root, "output", "mcmc_comparison"))
  f <- file.path(mcmc_dir, "mcmc_consolidated.RData")
  if (!file.exists(f)) { message("Skipping Figure 4: ", f, " not found"); return(invisible()) }

  suppressPackageStartupMessages(library(matrixStats))
  env <- new.env()
  load(f, envir = env)

  T.init <- 20
  algo_names <- c("normalNB", "laplacePoisson", "ZIP", "ZINB",
                  "normalNB_mcmc", "laplacePoisson_mcmc", "ZIP_mcmc", "ZINB_mcmc")
  labels <- c("TS-NB", "TS-Poisson", "TS-ZIP", "TS-ZINB",
              "TS-NB-MCMC", "TS-Poisson-MCMC", "TS-ZIP-MCMC", "TS-ZINB-MCMC")

  cumu_list <- lapply(algo_names, function(a) {
    m <- env[[paste0("cumu_regret_", a, "_all")]]
    m[, -(1:T.init), drop = FALSE]
  })
  names(cumu_list) <- labels

  T_eff <- ncol(cumu_list[[1]])
  avg_regret <- sapply(cumu_list, function(m) colMeans(m, na.rm = TRUE))

  trials <- rep(seq(T.init + 1, T.init + T_eff), length(labels))
  regret_data <- data.frame(
    t = trials,
    cumulative_regret = as.vector(avg_regret),
    algorithm = rep(labels, each = T_eff)
  )

  fig4_color <- c(
    "TS-Poisson" = "gray10", "TS-NB" = "gray30", "TS-ZIP" = "gray50", "TS-ZINB" = "gray70",
    "TS-Poisson-MCMC" = "gray10", "TS-NB-MCMC" = "gray30", "TS-ZIP-MCMC" = "gray50", "TS-ZINB-MCMC" = "gray70"
  )
  fig4_linetype <- c(
    "TS-Poisson" = "solid", "TS-NB" = "solid", "TS-ZIP" = "solid", "TS-ZINB" = "solid",
    "TS-Poisson-MCMC" = "dashed", "TS-NB-MCMC" = "dashed", "TS-ZIP-MCMC" = "dashed", "TS-ZINB-MCMC" = "dashed"
  )

  regret_plot <- ggplot(regret_data, aes(x = t, y = cumulative_regret, color = algorithm, linetype = algorithm)) +
    geom_line(linewidth = 0.8) +
    xlab("t") + ylab("Regret") +
    scale_color_manual(values = fig4_color) +
    scale_linetype_manual(values = fig4_linetype) +
    scale_y_continuous(breaks = seq(0, 100, by = 20)) +
    scale_x_continuous(breaks = seq(20, 200, by = 30)) +
    coord_cartesian(clip = "on", ylim = c(10, 100)) +
    theme(
      legend.position = "right",
      legend.key.size = unit(1, "cm"),
      legend.title = element_text(size = 10),
      legend.text = element_text(size = 10),
      axis.title = element_text(size = 14),
      axis.text = element_text(size = 14),
      panel.background = element_blank(),
      panel.grid = element_blank(),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.6)
    )

  time_list <- lapply(algo_names, function(a) env[[paste0("time_", a, "_all")]])
  names(time_list) <- labels

  box_data <- data.frame(
    Time = unlist(time_list),
    Algorithm = factor(rep(labels, sapply(time_list, length)),
                       levels = c("TS-NB", "TS-Poisson", "TS-ZIP", "TS-ZINB",
                                  "TS-NB-MCMC", "TS-Poisson-MCMC", "TS-ZIP-MCMC", "TS-ZINB-MCMC"))
  )

  box_plot <- ggplot(box_data, aes(x = Algorithm, y = Time)) +
    geom_boxplot(outlier.shape = 1) +
    geom_errorbar(stat = "boxplot", width = 0.25) +
    stat_summary(fun = mean, geom = "point", shape = 18, size = 2, color = "black") +
    ylab("Time (min)") +
    theme_bw() +
    theme(
      axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1, size = 12),
      axis.text.y = element_text(size = 14),
      axis.title = element_text(size = 14),
      panel.background = element_blank(),
      panel.grid = element_blank(),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.6)
    )

  combined <- box_plot + regret_plot + plot_layout(ncol = 2)
  ggsave(file.path(output_dir, "figure4_mcmc.pdf"), combined,
         width = 9, height = 5, dpi = 300)
  message("Saved figure4_mcmc.pdf")
}

generate_figure2()
generate_figure3()
generate_figure4()
cat("Done.\n")
