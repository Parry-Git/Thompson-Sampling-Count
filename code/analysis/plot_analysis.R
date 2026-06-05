#!/usr/bin/env Rscript
#
# Plot Figures 5 and 6 from consolidated analysis results.

suppressPackageStartupMessages({
  library(ggplot2)
  library(matrixStats)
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

input_dir <- get_arg("input", file.path(repo_root, "output", "analysis"))
output_dir <- get_arg("output", input_dir)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

linetype_map <- c(
  "TS-Poisson"      = "solid",
  "TS-NB"           = "twodash",
  "TS-ZIP"          = "dotted",
  "TS-ZINB"         = "dotdash",
  "Linear TS (log)" = "dashed",
  "Static"          = "longdash"
)
color_map <- c(
  "TS-Poisson"      = "gray10",
  "TS-NB"           = "gray60",
  "TS-ZIP"          = "gray80",
  "TS-ZINB"         = "gray40",
  "Linear TS (log)" = "gray20",
  "Static"          = "gray30"
)

# --- Figure 5: Real-data based simulation regret curves ---
generate_figure5 <- function() {
  process_env <- function(env_name, regret_type) {
    f <- file.path(input_dir, sprintf("consolidated_%s_%s.RData", env_name, regret_type))
    if (!file.exists(f)) { message("File not found: ", f); return(NULL) }

    env <- new.env()
    load(f, envir = env)

    algo_map <- list(
      "TS-Poisson"      = "laplacePoisson",
      "TS-NB"           = "normalNB",
      "Linear TS (log)" = "linearTSlog",
      "TS-ZIP"          = "ZIP",
      "TS-ZINB"         = "ZINB",
      "Static"          = "uniform"
    )

    T0 <- dim(env$optimal_reward_array)[3]
    results <- list()

    for (label in names(algo_map)) {
      var_name <- paste0("reward_", algo_map[[label]], "_all")
      reward_all <- env[[var_name]]
      regret_all <- env$optimal_reward_array - reward_all
      avg_user <- apply(regret_all, c(1, 3), mean, na.rm = TRUE)
      cumu_regret <- apply(avg_user, 1, cumsum)
      avg_regret <- rowMeans(cumu_regret, na.rm = TRUE)
      results[[label]] <- avg_regret
    }

    data.frame(
      t = rep(seq_len(T0), length(results)),
      cumulative_regret = unlist(results),
      algorithm = rep(names(results), each = T0),
      row.names = NULL
    )
  }

  regret_type <- get_arg("regret", "standard")
  dta_nb <- process_env("NB", regret_type)
  dta_zinb <- process_env("ZINB", regret_type)

  if (is.null(dta_nb) && is.null(dta_zinb)) {
    message("No data found for Figure 5")
    return(invisible())
  }

  plot_panel <- function(data, title) {
    ggplot(data, aes(x = t, y = cumulative_regret, linetype = algorithm, color = algorithm)) +
      geom_line(linewidth = 0.8) +
      xlab("t") + ylab("Regret") +
      scale_linetype_manual(values = linetype_map) +
      scale_color_manual(values = color_map) +
      scale_y_continuous(breaks = seq(0, 50, by = 10)) +
      scale_x_continuous(breaks = seq(0, 200, by = 40)) +
      coord_cartesian(clip = "on", ylim = c(0, 40), xlim = c(0, 200)) +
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

  panels <- list()
  if (!is.null(dta_nb)) panels$p1 <- plot_panel(dta_nb, "OP")
  if (!is.null(dta_zinb)) panels$p2 <- plot_panel(dta_zinb, "ZIOP")

  ref_data <- if (!is.null(dta_nb)) dta_nb else dta_zinb
  if (length(panels) == 2) {
    fig <- (panels$p1 + panels$p2) +
      plot_layout(guides = "collect") &
      theme(legend.position = "bottom",
            legend.key.width = unit(1.5, "cm"),
            legend.title = element_text(size = 12),
            legend.text = element_text(size = 12))
  } else {
    fig <- panels[[1]] +
      theme(legend.position = "bottom",
            legend.key.width = unit(1.5, "cm"),
            legend.title = element_text(size = 12),
            legend.text = element_text(size = 12))
  }

  ggsave(file.path(output_dir, "figure5_real_data.pdf"), fig,
         width = 8, height = 5, dpi = 300)
  message("Saved figure5_real_data.pdf")
}

# --- Figure 6: Off-policy evaluation boxplot ---
generate_figure6 <- function() {
  f <- file.path(input_dir, "est_reward_matrix.rds")
  if (!file.exists(f)) { message("File not found: ", f); return(invisible()) }

  est_reward_matrix <- readRDS(f)

  uniform_reward <- est_reward_matrix[, "uniform"]
  algo_labels <- c("TS-NB", "TS-Poisson", "Linear TS (log)", "TS-ZIP", "TS-ZINB")
  algo_cols <- c("normalNB", "laplacePoisson", "linearTSlog", "ZIP", "ZINB")

  S <- nrow(est_reward_matrix)
  boxdata <- data.frame(
    Algorithm = rep(algo_labels, each = S),
    Reward_Improvement = unlist(lapply(algo_cols, function(col) {
      est_reward_matrix[, col] - uniform_reward
    }))
  )
  boxdata$Algorithm <- factor(boxdata$Algorithm, levels = algo_labels)

  fig <- ggplot(boxdata, aes(x = Algorithm, y = Reward_Improvement)) +
    geom_boxplot(outlier.shape = 1) +
    geom_errorbar(stat = "boxplot", width = 0.25) +
    stat_summary(fun = mean, geom = "point", shape = 18, size = 2, color = "black") +
    ylab("Reward Improvement") +
    theme_bw() +
    theme(
      axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1, size = 12),
      axis.text.y = element_text(size = 14),
      axis.title = element_text(size = 14),
      panel.background = element_blank(),
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(colour = "black", fill = NA, linewidth = 0.6)
    )

  ggsave(file.path(output_dir, "figure6_offpolicy.pdf"), fig,
         width = 4, height = 4.5, dpi = 300)
  message("Saved figure6_offpolicy.pdf")
}

generate_figure5()
generate_figure6()
cat("Done.\n")
