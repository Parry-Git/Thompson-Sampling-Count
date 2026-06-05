#!/usr/bin/env Rscript
#
# Aggregate per-rep .RData files into consolidated results.
# --mode=simulation: Aggregate real_data_simulation.R output for Figure 5.
# --mode=offpolicy: Aggregate off_policy_eval.R output for Figure 6.
# --mode=mcmc: Aggregate run_mcmc_comparison.R output for Figure 4.

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit) == 0) return(default)
  sub(paste0("^--", name, "="), "", hit[[1]])
}
as_int_arg <- function(name, default) as.integer(get_arg(name, default))

script_dir <- tryCatch({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg)))
  else getwd()
}, error = function(e) getwd())
repo_root <- normalizePath(file.path(script_dir, "..", ".."))

mode <- get_arg("mode", "simulation")
input_dir <- get_arg("input", file.path(repo_root, "output", "analysis"))
out_dir <- get_arg("output", input_dir)
S_begin <- as_int_arg("begin", 1)
S_end <- as_int_arg("end", 50)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

if (mode == "simulation") {
  environment <- get_arg("env", "NB")
  regret_type <- get_arg("regret", "standard")
  N <- as_int_arg("N", 349)
  T0 <- as_int_arg("T", 200)
  S <- S_end - S_begin + 1

  algo_names <- c("normalNB", "laplacePoisson", "linearTSlog", "ZIP", "ZINB", "uniform")

  reward_arrays <- setNames(
    lapply(algo_names, function(a) array(NA_real_, dim = c(S, N, T0))),
    algo_names
  )
  optimal_reward_array <- array(NA_real_, dim = c(S, N, T0))

  for (s in S_begin:S_end) {
    idx <- s - S_begin + 1
    f <- file.path(input_dir, sprintf("real_data_sim_%s_%s_rep%d.RData", environment, regret_type, s))
    tryCatch({
      env <- new.env()
      load(f, envir = env)
      optimal_reward_array[idx, , ] <- env$optimal_reward_all
      reward_arrays$normalNB[idx, , ] <- env$reward_normalNB
      reward_arrays$laplacePoisson[idx, , ] <- env$reward_laplacePoisson
      reward_arrays$linearTSlog[idx, , ] <- env$reward_linearTSlog
      reward_arrays$ZIP[idx, , ] <- env$reward_ZIP
      reward_arrays$ZINB[idx, , ] <- env$reward_ZINB
      reward_arrays$uniform[idx, , ] <- env$reward_uniform
    }, error = function(e) message(sprintf("Skipping rep %d: %s", s, e$message)))
  }

  reward_normalNB_all <- reward_arrays$normalNB
  reward_laplacePoisson_all <- reward_arrays$laplacePoisson
  reward_linearTSlog_all <- reward_arrays$linearTSlog
  reward_ZIP_all <- reward_arrays$ZIP
  reward_ZINB_all <- reward_arrays$ZINB
  reward_uniform_all <- reward_arrays$uniform

  out_file <- file.path(out_dir, sprintf("consolidated_%s_%s.RData", environment, regret_type))
  save(optimal_reward_array, reward_normalNB_all, reward_laplacePoisson_all,
       reward_linearTSlog_all, reward_ZIP_all, reward_ZINB_all, reward_uniform_all,
       file = out_file)
  message("Saved ", out_file)

} else if (mode == "offpolicy") {
  S <- S_end - S_begin + 1
  est_reward_matrix <- matrix(NA_real_, nrow = S, ncol = 7,
    dimnames = list(NULL, c("normalNB", "laplacePoisson", "linearTSlog",
                            "linearTS", "ZIP", "ZINB", "uniform")))

  for (s in S_begin:S_end) {
    idx <- s - S_begin + 1
    f <- file.path(input_dir, sprintf("off_policy_eval_rep%d.RData", s))
    tryCatch({
      env <- new.env()
      load(f, envir = env)
      est_reward_matrix[idx, "normalNB"] <- env$est_reward_normalNB
      est_reward_matrix[idx, "laplacePoisson"] <- env$est_reward_laplacePoisson
      est_reward_matrix[idx, "linearTSlog"] <- env$est_reward_linearTSlog
      est_reward_matrix[idx, "linearTS"] <- env$est_reward_linearTS
      est_reward_matrix[idx, "ZIP"] <- env$est_reward_ZIP
      est_reward_matrix[idx, "ZINB"] <- env$est_reward_ZINB
      est_reward_matrix[idx, "uniform"] <- env$est_reward_uniform
    }, error = function(e) message(sprintf("Skipping rep %d: %s", s, e$message)))
  }

  out_file <- file.path(out_dir, "est_reward_matrix.rds")
  saveRDS(est_reward_matrix, out_file)
  message("Saved ", out_file)

} else if (mode == "mcmc") {
  mcmc_dir <- get_arg("input", file.path(repo_root, "output", "mcmc_comparison"))
  T0 <- as_int_arg("T", 200)
  S <- S_end - S_begin + 1

  algo_names <- c("normalNB", "laplacePoisson", "ZIP", "ZINB",
                  "normalNB_mcmc", "laplacePoisson_mcmc", "ZIP_mcmc", "ZINB_mcmc")

  cumu_all <- setNames(lapply(algo_names, function(a) matrix(NA_real_, nrow = S, ncol = T0)), algo_names)
  regret_all <- setNames(lapply(algo_names, function(a) matrix(NA_real_, nrow = S, ncol = T0)), algo_names)
  time_all <- setNames(lapply(algo_names, function(a) numeric(S)), algo_names)

  for (s in S_begin:S_end) {
    idx <- s - S_begin + 1
    for (algo in algo_names) {
      f <- file.path(mcmc_dir, sprintf("%s_%d.RData", algo, s))
      tryCatch({
        env <- new.env()
        load(f, envir = env)
        cumu_var <- paste0("cumu_regret_", algo, "_hist")
        regret_var <- paste0("regret_", algo, "_hist")
        time_var <- paste0("time_", algo)
        cumu_all[[algo]][idx, ] <- env[[cumu_var]]
        regret_all[[algo]][idx, ] <- env[[regret_var]]
        time_all[[algo]][idx] <- as.numeric(env[[time_var]])
      }, error = function(e) message(sprintf("Skipping %s rep %d: %s", algo, s, e$message)))
    }
  }

  for (algo in algo_names) {
    cumu_var <- paste0("cumu_regret_", algo, "_all")
    regret_var <- paste0("regret_", algo, "_all")
    time_var <- paste0("time_", algo, "_all")
    assign(cumu_var, cumu_all[[algo]])
    assign(regret_var, regret_all[[algo]])
    assign(time_var, time_all[[algo]])
  }

  out_file <- file.path(out_dir, "mcmc_consolidated.RData")
  save(list = c(paste0("cumu_regret_", algo_names, "_all"),
                paste0("regret_", algo_names, "_all"),
                paste0("time_", algo_names, "_all")),
       file = out_file)
  message("Saved ", out_file)
}

message("Done.")
