#!/usr/bin/env Rscript
#
# Laplace vs MCMC comparison (Figure 4).
# Setting 7 (ZIOP, omega=1): runs 4 Laplace + 4 MCMC algorithms with timing.

suppressPackageStartupMessages({
  library(MASS)
  library(parallel)
})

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

source(file.path(repo_root, "code", "R", "utils.R"))
source(file.path(repo_root, "code", "R", "algorithms.R"))
source(file.path(repo_root, "code", "R", "update.R"))
source(file.path(repo_root, "code", "R", "update_mcmc.R"))

out_dir <- get_arg("output", file.path(repo_root, "output", "mcmc_comparison"))
S_begin <- as_int_arg("begin", 1)
S_end <- as_int_arg("end", 20)
cores <- max(1L, as_int_arg("cores", 1))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

T0 <- as_int_arg("T", 200)
T.init <- as_int_arg("Tinit", 20)
K <- 20
num_cov <- 4
alpha <- 1
gam <- 1  # moderate overdispersion (Setting 7)

set.seed(123)
gamma0 <- rnorm(num_cov, 0, 1)
gamma0 <- gamma0 / sqrt(sum(gamma0^2))
beta0 <- rnorm(num_cov, 0, 1)
beta0 <- beta0 / sqrt(sum(beta0^2))

generate_context <- function(s, t, K, num_cov) {
  set.seed(123 + s + t)
  context_original <- mvrnorm(K, rep(0, num_cov), diag(1, nrow = num_cov))
  t(apply(context_original, 1, function(row) row / sqrt(sum(row^2))))
}

compute_env <- function(context, beta, gamma, gam) {
  zero_part <- exp(context %*% gamma) / (1 + exp(context %*% gamma))
  poisson_part <- exp(context %*% beta)
  optimal_reward <- max((1 - zero_part) * poisson_part)
  stochastic_zero_part <- rbinom(nrow(context), 1, 1 - zero_part)
  theta <- rgamma(1, shape = gam, rate = gam)
  list(zero_part = zero_part, poisson_part = poisson_part,
       optimal_reward = optimal_reward,
       stochastic_zero = stochastic_zero_part, theta = theta)
}

evaluate_policy <- function(s) {
  set.seed(123 + s)

  mu_prior <- rep(0, num_cov)
  Sigma_prior <- diag(1, nrow = num_cov)

  tryCatch({
    # --- TS-NB (Laplace) ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t <= T.init) {
        arm <- sample(K, 1)
      } else {
        arm <- apply_normalNB(ctx, beta_est)
      }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      if (t >= T.init) {
        p <- update_normalNB(Y, X, alpha)
        beta_est <- p$beta_normalNB
      }
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_normalNB <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_normalNB_hist <- cumu_hist; regret_normalNB_hist <- regret_hist

    # --- TS-Poisson (Laplace) ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t <= T.init) { arm <- sample(K, 1) } else { arm <- apply_laplacePoisson(ctx, beta_est) }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      if (t >= T.init) {
        p <- update_laplacePoisson(Y, X, alpha)
        beta_est <- p$beta_laplacePoisson
      }
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_laplacePoisson <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_laplacePoisson_hist <- cumu_hist; regret_laplacePoisson_hist <- regret_hist

    # --- TS-ZIP (Laplace) ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t <= T.init) { arm <- sample(K, 1) } else { arm <- apply_ZIP(ctx, beta_est, gamma_est) }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      if (t >= T.init) {
        p <- update_ZIP(Y, X, alpha)
        beta_est <- p$beta_ZIP; gamma_est <- p$gamma_ZIP
      }
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_ZIP <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_ZIP_hist <- cumu_hist; regret_ZIP_hist <- regret_hist

    # --- TS-ZINB (Laplace) ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t <= T.init) { arm <- sample(K, 1) } else { arm <- apply_ZINB(ctx, beta_est, gamma_est) }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      if (t >= T.init) {
        p <- update_ZINB(Y, X, alpha)
        beta_est <- p$beta_ZINB; gamma_est <- p$gamma_ZINB
      }
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_ZINB <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_ZINB_hist <- cumu_hist; regret_ZINB_hist <- regret_hist

    # --- TS-NB-MCMC ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t > 1) {
        arm <- apply_normalNB(ctx, beta_est)
      } else {
        arm <- apply_normalNB(ctx, mvrnorm(1, mu_prior, Sigma_prior))
      }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      p <- update_normalNB_mcmc(Y, X)
      beta_est <- p$beta_normalNB_mcmc
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_normalNB_mcmc <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_normalNB_mcmc_hist <- cumu_hist; regret_normalNB_mcmc_hist <- regret_hist

    # --- TS-Poisson-MCMC ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t > 1) {
        arm <- apply_laplacePoisson(ctx, beta_est)
      } else {
        arm <- apply_laplacePoisson(ctx, mvrnorm(1, mu_prior, Sigma_prior))
      }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      p <- update_laplacePoisson_mcmc(Y, X)
      beta_est <- p$beta_laplacePoisson_mcmc
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_laplacePoisson_mcmc <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_laplacePoisson_mcmc_hist <- cumu_hist; regret_laplacePoisson_mcmc_hist <- regret_hist

    # --- TS-ZIP-MCMC ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t > 1) {
        arm <- apply_ZIP(ctx, beta_est, gamma_est)
      } else {
        arm <- apply_ZIP(ctx, mvrnorm(1, mu_prior, Sigma_prior), mvrnorm(1, mu_prior, Sigma_prior))
      }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      p <- update_zip_mcmc(Y, X)
      beta_est <- p$beta_zip_mcmc; gamma_est <- p$gamma_zip_mcmc
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_ZIP_mcmc <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_ZIP_mcmc_hist <- cumu_hist; regret_ZIP_mcmc_hist <- regret_hist

    # --- TS-ZINB-MCMC ---
    start_time <- Sys.time()
    cumu <- 0; cumu_hist <- regret_hist <- numeric(T0)
    Y <- NULL; X <- NULL
    for (t in seq_len(T0)) {
      ctx <- generate_context(s, t, K, num_cov)
      if (t > 1) {
        arm <- apply_ZINB(ctx, beta_est, gamma_est)
      } else {
        arm <- apply_ZINB(ctx, mvrnorm(1, mu_prior, Sigma_prior), mvrnorm(1, mu_prior, Sigma_prior))
      }
      env <- compute_env(ctx, beta0, gamma0, gam)
      er <- (1 - env$zero_part[arm]) * env$poisson_part[arm]
      regret <- env$optimal_reward - er
      cumu <- cumu + regret
      y <- env$stochastic_zero[arm] * rpois(1, env$poisson_part[arm] * env$theta)
      Y <- c(Y, y); X <- rbind(X, ctx[arm, ])
      p <- update_zinb_mcmc(Y, X)
      beta_est <- p$beta_zinb_mcmc; gamma_est <- p$gamma_zinb_mcmc
      cumu_hist[t] <- cumu; regret_hist[t] <- regret
    }
    time_ZINB_mcmc <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
    cumu_regret_ZINB_mcmc_hist <- cumu_hist; regret_ZINB_mcmc_hist <- regret_hist

    # --- Save results ---
    save(cumu_regret_normalNB_hist, regret_normalNB_hist, time_normalNB,
         file = file.path(out_dir, sprintf("normalNB_%d.RData", s)))
    save(cumu_regret_laplacePoisson_hist, regret_laplacePoisson_hist, time_laplacePoisson,
         file = file.path(out_dir, sprintf("laplacePoisson_%d.RData", s)))
    save(cumu_regret_ZIP_hist, regret_ZIP_hist, time_ZIP,
         file = file.path(out_dir, sprintf("ZIP_%d.RData", s)))
    save(cumu_regret_ZINB_hist, regret_ZINB_hist, time_ZINB,
         file = file.path(out_dir, sprintf("ZINB_%d.RData", s)))
    save(cumu_regret_normalNB_mcmc_hist, regret_normalNB_mcmc_hist, time_normalNB_mcmc,
         file = file.path(out_dir, sprintf("normalNB_mcmc_%d.RData", s)))
    save(cumu_regret_laplacePoisson_mcmc_hist, regret_laplacePoisson_mcmc_hist, time_laplacePoisson_mcmc,
         file = file.path(out_dir, sprintf("laplacePoisson_mcmc_%d.RData", s)))
    save(cumu_regret_ZIP_mcmc_hist, regret_ZIP_mcmc_hist, time_ZIP_mcmc,
         file = file.path(out_dir, sprintf("ZIP_mcmc_%d.RData", s)))
    save(cumu_regret_ZINB_mcmc_hist, regret_ZINB_mcmc_hist, time_ZINB_mcmc,
         file = file.path(out_dir, sprintf("ZINB_mcmc_%d.RData", s)))

    message(sprintf("Rep %d done.", s))
  }, error = function(e) {
    message(sprintf("Error in rep %d: %s", s, e$message))
  })
}

message(sprintf("Running Laplace vs MCMC comparison: reps=%d-%d, cores=%d", S_begin, S_end, cores))
mclapply(S_begin:S_end, evaluate_policy, mc.cores = cores)
message("Done.")
