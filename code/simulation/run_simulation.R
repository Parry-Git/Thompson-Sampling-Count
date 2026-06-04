#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
cmd_args_full <- commandArgs(trailingOnly = FALSE)

get_arg <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit) == 0) return(default)
  sub(paste0("^--", name, "="), "", hit[[1]])
}
as_int_arg <- function(name, default) as.integer(get_arg(name, default))
as_num_arg <- function(name, default) as.numeric(get_arg(name, default))

script_dir <- tryCatch({
  file_arg <- grep("^--file=", cmd_args_full, value = TRUE)
  if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg)))
  else getwd()
}, error = function(e) getwd())

repo_root <- normalizePath(file.path(script_dir, "..", ".."))

suppressPackageStartupMessages({
  library(MASS)
  library(matrixStats)
  library(ggplot2)
  library(parallel)
})

source(file.path(repo_root, "code", "R", "utils.R"))
source(file.path(repo_root, "code", "R", "algorithms.R"))
source(file.path(repo_root, "code", "R", "update.R"))

out_dir <- get_arg("out", file.path(repo_root, "output", "simulation"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

seed <- as_int_arg("seed", 20260531)
reps <- as_int_arg("reps", 200)
T0 <- as_int_arg("T", 1000)
K <- as_int_arg("K", 20)
num_cov <- as_int_arg("d", 4)
T.init <- as_int_arg("tau", 20)
alpha <- as_num_arg("alpha", 1)
cores <- max(1L, as_int_arg("cores", 1))
settings_arg <- get_arg("settings", "1,2,3,4,5,6,7,8")
settings_to_run <- as.integer(strsplit(settings_arg, ",")[[1]])

settings <- data.frame(
  setting = 1:8,
  family = c("OP", "OP", "OP", "OP", "ZIOP", "ZIOP", "ZIOP", "ZIOP"),
  omega = c(Inf, 25, 1, 0.25, Inf, 25, 1, 0.25),
  label = c("Poisson", "OP_low", "OP_moderate", "OP_high",
            "ZIP", "ZIOP_low", "ZIOP_moderate", "ZIOP_high"),
  stringsAsFactors = FALSE
)

algorithm_names <- c("TS-Poisson", "TS-NB", "Linear TS (log)", "TS-ZIP", "TS-ZINB")

safe_update <- function(expr, fallback) {
  tryCatch(expr, error = function(e) fallback)
}

draw_lambda <- function(omega) {
  if (is.infinite(omega)) 1 else rgamma(1, shape = omega, rate = omega)
}

evaluate_policy_paper <- function(beta, gamma, setting_row, rep_id) {
  b_linearTSlog <- rep(0, num_cov)
  B_linearTSlog <- diag(1, nrow = num_cov)

  cumu <- setNames(rep(0, length(algorithm_names)), algorithm_names)
  hist <- matrix(NA_real_, nrow = T0, ncol = length(algorithm_names),
                 dimnames = list(NULL, algorithm_names))

  Y_normalNB <- Y_laplacePoisson <- Y_ZIP <- Y_ZINB <- NULL
  X_normalNB <- X_laplacePoisson <- X_ZIP <- X_ZINB <- NULL
  beta_linearTSlog <- beta_normalNB <- beta_laplacePoisson <- beta_ZIP <- beta_ZINB <- rep(0, num_cov)
  gamma_ZIP <- gamma_ZINB <- rep(0, num_cov)

  for (t in seq_len(T0)) {
    context_original <- mvrnorm(K, rep(0, num_cov), diag(1, nrow = num_cov))
    context <- t(apply(context_original, 1, function(row) row / sqrt(sum(row^2))))

    if (t <= T.init) {
      initial_action <- ((t - 1) %% K) + 1
      arms <- setNames(rep(initial_action, length(algorithm_names)), algorithm_names)
    } else {
      arms <- c(
        "TS-Poisson"     = apply_laplacePoisson(context, beta_laplacePoisson),
        "TS-NB"          = apply_normalNB(context, beta_normalNB),
        "Linear TS (log)"= apply_linearTS(context, beta_linearTSlog),
        "TS-ZIP"         = apply_ZIP(context, beta_ZIP, gamma_ZIP),
        "TS-ZINB"        = apply_ZINB(context, beta_ZINB, gamma_ZINB)
      )
    }

    poisson_part <- as.vector(exp(context %*% beta))
    if (setting_row$family == "ZIOP") {
      zero_part <- as.vector(exp(context %*% gamma) / (1 + exp(context %*% gamma)))
      expected_all <- (1 - zero_part) * poisson_part
    } else {
      zero_part <- rep(0, K)
      expected_all <- poisson_part
    }
    optimal_reward <- max(expected_all)
    expected <- expected_all[arms]
    names(expected) <- algorithm_names

    lambda <- draw_lambda(setting_row$omega)
    structural_nonzero <- if (setting_row$family == "ZIOP") {
      rbinom(K, 1, 1 - zero_part)
    } else {
      rep(1, K)
    }
    reward_count <- function(arm) structural_nonzero[arm] * rpois(1, poisson_part[arm] * lambda)

    y <- c(
      "TS-Poisson"      = reward_count(arms[["TS-Poisson"]]),
      "TS-NB"           = reward_count(arms[["TS-NB"]]),
      "Linear TS (log)" = log(reward_count(arms[["Linear TS (log)"]]) + 0.1),
      "TS-ZIP"          = reward_count(arms[["TS-ZIP"]]),
      "TS-ZINB"         = reward_count(arms[["TS-ZINB"]])
    )

    cumu <- cumu + (optimal_reward - expected)
    hist[t, ] <- cumu

    Y_normalNB <- c(Y_normalNB, y[["TS-NB"]])
    Y_laplacePoisson <- c(Y_laplacePoisson, y[["TS-Poisson"]])
    Y_ZIP <- c(Y_ZIP, y[["TS-ZIP"]])
    Y_ZINB <- c(Y_ZINB, y[["TS-ZINB"]])
    X_normalNB <- rbind(X_normalNB, context[arms[["TS-NB"]], ])
    X_laplacePoisson <- rbind(X_laplacePoisson, context[arms[["TS-Poisson"]], ])
    X_ZIP <- rbind(X_ZIP, context[arms[["TS-ZIP"]], ])
    X_ZINB <- rbind(X_ZINB, context[arms[["TS-ZINB"]], ])

    para_linearTSlog <- update_linearTS(
      y[["Linear TS (log)"]],
      context[arms[["Linear TS (log)"]], , drop = FALSE],
      b_linearTSlog, B_linearTSlog, alpha
    )
    b_linearTSlog <- para_linearTSlog$b_t
    B_linearTSlog <- para_linearTSlog$B_t
    beta_linearTSlog <- para_linearTSlog$beta_linearTS

    if (t >= T.init) {
      para_normalNB <- safe_update(update_normalNB(Y_normalNB, X_normalNB, alpha),
                                   list(beta_normalNB = beta_normalNB))
      beta_normalNB <- para_normalNB$beta_normalNB
      para_laplacePoisson <- safe_update(update_laplacePoisson(Y_laplacePoisson, X_laplacePoisson, alpha),
                                         list(beta_laplacePoisson = beta_laplacePoisson))
      beta_laplacePoisson <- para_laplacePoisson$beta_laplacePoisson
      para_ZIP <- safe_update(update_ZIP(Y_ZIP, X_ZIP, alpha),
                              list(beta_ZIP = beta_ZIP, gamma_ZIP = gamma_ZIP))
      beta_ZIP <- para_ZIP$beta_ZIP
      gamma_ZIP <- para_ZIP$gamma_ZIP
      para_ZINB <- safe_update(update_ZINB(Y_ZINB, X_ZINB, alpha),
                               list(beta_ZINB = beta_ZINB, gamma_ZINB = gamma_ZINB))
      beta_ZINB <- para_ZINB$beta_ZINB
      gamma_ZINB <- para_ZINB$gamma_ZINB
    }
  }

  data.frame(
    setting = setting_row$setting,
    setting_label = setting_row$label,
    rep = rep_id,
    t = rep(seq_len(T0), times = length(algorithm_names)),
    algorithm = rep(algorithm_names, each = T0),
    cumulative_regret = as.vector(hist[, algorithm_names]),
    row.names = NULL
  )
}

run_setting <- function(setting_id) {
  setting_row <- settings[settings$setting == setting_id, ]
  set.seed(seed + setting_id)
  beta0 <- rnorm(num_cov, 0, 1)
  gamma0 <- rnorm(num_cov, 0, 1)
  beta <- beta0 / sqrt(sum(beta0^2))
  gamma <- gamma0 / sqrt(sum(gamma0^2))

  message(sprintf("Running setting %d (%s): reps=%d, T=%d, K=%d, cores=%d",
                  setting_id, setting_row$label, reps, T0, K, cores))
  t0 <- proc.time()
  rep_results <- mclapply(seq_len(reps), function(r) {
    set.seed(seed + setting_id * 100000 + r)
    suppressWarnings(evaluate_policy_paper(beta, gamma, setting_row, r))
  }, mc.cores = cores)
  raw <- do.call(rbind, rep_results)
  raw_file <- file.path(out_dir, sprintf("setting_%02d_%s_raw.csv", setting_id, setting_row$label))
  write.csv(raw, raw_file, row.names = FALSE)

  avg <- aggregate(cumulative_regret ~ setting + setting_label + t + algorithm, raw, mean)
  se <- aggregate(cumulative_regret ~ setting + setting_label + t + algorithm, raw,
                  function(x) sd(x) / sqrt(length(x)))
  names(se)[names(se) == "cumulative_regret"] <- "se"
  avg <- merge(avg, se, by = c("setting", "setting_label", "t", "algorithm"))
  avg$lower_95 <- avg$cumulative_regret - qnorm(0.975) * avg$se
  avg$upper_95 <- avg$cumulative_regret + qnorm(0.975) * avg$se
  avg_file <- file.path(out_dir, sprintf("setting_%02d_%s_summary.csv", setting_id, setting_row$label))
  write.csv(avg, avg_file, row.names = FALSE)

  fig <- ggplot(avg, aes(x = t, y = cumulative_regret, color = algorithm)) +
    geom_line(linewidth = 0.7) +
    geom_ribbon(aes(ymin = lower_95, ymax = upper_95, fill = algorithm),
                alpha = 0.12, color = NA) +
    labs(x = "t", y = "Cumulative regret",
         title = sprintf("Setting %d: %s", setting_id, setting_row$label)) +
    theme_minimal(base_size = 12)
  fig_file <- file.path(out_dir, sprintf("setting_%02d_%s_regret.png", setting_id, setting_row$label))
  ggsave(fig_file, fig, width = 7, height = 5, dpi = 150)

  elapsed <- proc.time() - t0
  message(sprintf("Finished setting %d in %.1f sec", setting_id, elapsed[["elapsed"]]))
  avg
}

all_avg <- do.call(rbind, lapply(settings_to_run, run_setting))
combined_file <- file.path(out_dir, "summary_all_settings.csv")
write.csv(all_avg, combined_file, row.names = FALSE)

final <- all_avg[ave(all_avg$t, all_avg$setting, all_avg$algorithm, FUN = max) == all_avg$t,
                 c("setting", "setting_label", "algorithm", "t", "cumulative_regret", "se")]
final <- final[order(final$setting, final$algorithm), ]
write.csv(final, file.path(out_dir, "final_regret.csv"), row.names = FALSE)
cat("\n=== Final cumulative regret at T =", T0, "===\n")
print(final)
