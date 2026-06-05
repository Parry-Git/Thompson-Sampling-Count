#!/usr/bin/env Rscript
#
# Real-data based simulation (Section 7, Figure 5).
# Runs TS algorithms on per-user NB/ZINB environments built from Drink Less MRT data.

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

source(file.path(script_dir, "algorithms_analysis.R"))
source(file.path(script_dir, "update_analysis.R"))

data_dir <- get_arg("data", file.path(repo_root, "data"))
out_dir <- get_arg("output", file.path(repo_root, "output", "analysis"))
environment <- get_arg("env", "NB")
prior_type <- get_arg("prior", "historical")
regret_type <- get_arg("regret", "standard")
S_begin <- as_int_arg("begin", 1)
S_end <- as_int_arg("end", 20)
cores <- max(1L, as_int_arg("cores", 1))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

N <- as_int_arg("N", 100)
T0 <- as_int_arg("T", 200)
K <- 2
num_cov <- 7
lambda <- 1
alpha <- 1

if (regret_type == "clipped") {
  p_min <- 0.01; p_max <- 0.99
} else {
  p_min <- 0; p_max <- 1
}

dataset <- readRDS(file.path(data_dir, "derived", "data_drinkless.rds"))
id <- unique(dataset$ID)

load_env_params <- function(env, param_dir) {
  beta_files <- list.files(param_dir, pattern = sprintf("beta_all_%s", tolower(env)), full.names = TRUE)
  beta_all <- do.call(c, lapply(sort(beta_files), readRDS))
  gamma_all <- NULL
  if (env == "ZINB") {
    gamma_files <- list.files(param_dir, pattern = "gamma_all_zinb", full.names = TRUE)
    gamma_all <- do.call(c, lapply(sort(gamma_files), readRDS))
  }
  list(beta_all = beta_all, gamma_all = gamma_all)
}

load_priors <- function(prior_type, param_dir, num_cov) {
  if (prior_type == "non-informative") {
    list(
      beta_prior_normal = rep(0, num_cov), beta_prior_poisson = rep(0, num_cov),
      beta_prior_nb = rep(0, num_cov), beta_prior_zip = rep(0, num_cov),
      beta_prior_zinb = rep(0, num_cov), gamma_prior_zip = rep(0, num_cov),
      gamma_prior_zinb = rep(0, num_cov)
    )
  } else {
    bpz <- readRDS(file.path(param_dir, "beta_prior_zip.rds"))
    bpzn <- readRDS(file.path(param_dir, "beta_prior_zinb.rds"))
    list(
      beta_prior_normal = readRDS(file.path(param_dir, "beta_prior_normal.rds")),
      beta_prior_poisson = readRDS(file.path(param_dir, "beta_prior_poisson.rds")),
      beta_prior_nb = readRDS(file.path(param_dir, "beta_prior_negbin.rds")),
      beta_prior_zip = bpz[!grepl("^b_zi_", names(bpz))],
      beta_prior_zinb = bpzn[!grepl("^b_zi_", names(bpzn))],
      gamma_prior_zip = bpz[grepl("^b_zi_", names(bpz))],
      gamma_prior_zinb = bpzn[grepl("^b_zi_", names(bpzn))]
    )
  }
}

env_params <- load_env_params(environment, out_dir)
priors <- load_priors(prior_type, out_dir, num_cov)

evaluate_policy <- function(s) {
  set.seed(123 + s)
  optimal_reward_all <- matrix(nrow = N, ncol = T0)
  reward_normalNB <- reward_laplacePoisson <- reward_linearTSlog <- matrix(nrow = N, ncol = T0)
  reward_ZIP <- reward_ZINB <- reward_uniform <- matrix(nrow = N, ncol = T0)

  random_users <- sample(1:N, N, replace = TRUE)
  id_s <- id[random_users]

  for (i in seq_len(N)) {
    tryCatch({
      b_linearTSlog <- rep(0, num_cov)
      B_linearTSlog <- diag(1, nrow = num_cov)
      mu_linearTSlog <- priors$beta_prior_normal
      mu_normalNB <- priors$beta_prior_nb
      mu_laplacePoisson <- priors$beta_prior_poisson
      mubeta_ZIP <- priors$beta_prior_zip
      mubeta_ZINB <- priors$beta_prior_zinb
      mugamma_ZIP <- priors$gamma_prior_zip
      mugamma_ZINB <- priors$gamma_prior_zinb

      var_linearTSlog <- var_normalNB <- var_laplacePoisson <- diag(1, nrow = num_cov)
      var_beta_ZIP <- var_beta_ZINB <- var_gamma_ZIP <- var_gamma_ZINB <- diag(1, nrow = num_cov)

      Y_normalNB <- Y_laplacePoisson <- Y_ZIP <- Y_ZINB <- c()
      X_normalNB <- X_laplacePoisson <- X_ZIP <- X_ZINB <- matrix(nrow = T0, ncol = num_cov)

      dataset_i <- dataset[dataset$ID == id_s[i], ]
      context_i <- dataset_i[, c("age", "gender", "AUDIT_score")]

      beta_i <- env_params$beta_all[[i]]
      beta_i <- beta_i[!grepl("^b_zi_", names(beta_i))]
      true_beta_i <- matrix(as.numeric(beta_i), nrow = num_cov)

      if (environment == "ZINB") {
        true_gamma_i <- matrix(as.numeric(env_params$gamma_all[[i]]), nrow = num_cov)
      }

      for (t in seq_len(T0)) {
        context_it <- as.numeric(context_i[1, ])
        arm_m <- matrix(c(1, 0, 1, 1), nrow = 2, ncol = 2, byrow = TRUE)
        context_it_matrix <- matrix(rep(context_it, 2), nrow = 2, byrow = TRUE)
        t_normalize <- 2 * ((t - 1) / (T0 - 1)) - 1
        context <- cbind(arm_m[, 1], t_normalize, context_it_matrix, arm_m[, 2], arm_m[, 2] * t_normalize)

        prob_nNB <- apply_normalNB(context, mu_normalNB, var_normalNB, alpha, p_min, p_max)$prob
        prob_lP <- apply_laplacePoisson(context, mu_laplacePoisson, var_laplacePoisson, alpha, p_min, p_max)$prob
        prob_lTS <- apply_linearTS(context, mu_linearTSlog, var_linearTSlog, alpha, p_min, p_max)$prob
        prob_z <- apply_ZIP(context, mubeta_ZIP, mugamma_ZIP, var_beta_ZIP, var_gamma_ZIP, alpha, p_min, p_max)$prob
        prob_zn <- apply_ZINB(context, mubeta_ZINB, mugamma_ZINB, var_beta_ZINB, var_gamma_ZINB, alpha, p_min, p_max)$prob
        prob_uniform <- 0.6

        arm_normalNB <- sample(K, 1, prob = c(1 - prob_nNB, prob_nNB))
        arm_laplacePoisson <- sample(K, 1, prob = c(1 - prob_lP, prob_lP))
        arm_linearTSlog <- sample(K, 1, prob = c(1 - prob_lTS, prob_lTS))
        arm_ZIP <- sample(K, 1, prob = c(1 - prob_z, prob_z))
        arm_ZINB <- sample(K, 1, prob = c(1 - prob_zn, prob_zn))
        arm_uniform <- sample(K, 1, prob = c(1 - prob_uniform, prob_uniform))

        if (environment == "ZINB") {
          zero_part <- exp(context %*% true_gamma_i) / (1 + exp(context %*% true_gamma_i))
          poisson_part <- exp(context %*% true_beta_i)
          optimal_arm <- which.max((1 - zero_part) * poisson_part)
          optimal_prob <- ifelse(optimal_arm == 2, p_max, p_min)
          cal_er <- function(prob) prob * (1 - zero_part[2]) * poisson_part[2] + (1 - prob) * (1 - zero_part[1]) * poisson_part[1]

          stochastic_zero <- rbinom(K, 1, 1 - zero_part)
          gam_shape <- 1.56
          theta <- rgamma(1, shape = gam_shape, rate = gam_shape)
          y_nNB <- stochastic_zero[arm_normalNB] * rpois(1, poisson_part[arm_normalNB] * theta)
          y_lP <- stochastic_zero[arm_laplacePoisson] * rpois(1, poisson_part[arm_laplacePoisson] * theta)
          y_lTS <- log(stochastic_zero[arm_linearTSlog] * rpois(1, poisson_part[arm_linearTSlog] * theta) + 0.1)
          y_z <- stochastic_zero[arm_ZIP] * rpois(1, poisson_part[arm_ZIP] * theta)
          y_zn <- stochastic_zero[arm_ZINB] * rpois(1, poisson_part[arm_ZINB] * theta)
        } else {
          poisson_part <- exp(context %*% true_beta_i)
          optimal_arm <- which.max(poisson_part)
          optimal_prob <- ifelse(optimal_arm == 2, p_max, p_min)
          cal_er <- function(prob) prob * poisson_part[2] + (1 - prob) * poisson_part[1]

          gam_shape <- 1.56
          theta <- rgamma(1, shape = gam_shape, rate = gam_shape)
          y_nNB <- rpois(1, poisson_part[arm_normalNB] * theta)
          y_lP <- rpois(1, poisson_part[arm_laplacePoisson] * theta)
          y_lTS <- log(rpois(1, poisson_part[arm_linearTSlog] * theta) + 0.1)
          y_z <- rpois(1, poisson_part[arm_ZIP] * theta)
          y_zn <- rpois(1, poisson_part[arm_ZINB] * theta)
        }

        optimal_reward_all[i, t] <- cal_er(optimal_prob)
        reward_normalNB[i, t] <- cal_er(prob_nNB)
        reward_laplacePoisson[i, t] <- cal_er(prob_lP)
        reward_linearTSlog[i, t] <- cal_er(prob_lTS)
        reward_ZIP[i, t] <- cal_er(prob_z)
        reward_ZINB[i, t] <- cal_er(prob_zn)
        reward_uniform[i, t] <- cal_er(prob_uniform)

        Y_normalNB[t] <- y_nNB
        Y_laplacePoisson[t] <- y_lP
        Y_ZIP[t] <- y_z
        Y_ZINB[t] <- y_zn
        X_normalNB[t, ] <- context[arm_normalNB, ]
        X_laplacePoisson[t, ] <- context[arm_laplacePoisson, ]
        X_ZIP[t, ] <- context[arm_ZIP, ]
        X_ZINB[t, ] <- context[arm_ZINB, ]

        para_lTS <- update_linearTS(y_lTS, context[arm_linearTSlog, , drop = FALSE],
                                    b_linearTSlog, B_linearTSlog, num_cov, lambda, priors$beta_prior_normal)
        b_linearTSlog <- para_lTS$b_t
        B_linearTSlog <- para_lTS$B_t
        var_linearTSlog <- para_lTS$variance
        mu_linearTSlog <- para_lTS$mu_linearTS

        para_nNB <- update_normalNB(Y_normalNB, X_normalNB[1:t, , drop = FALSE], t, lambda, priors$beta_prior_nb, num_cov)
        mu_normalNB <- para_nNB$mu_normalNB
        var_normalNB <- para_nNB$variance

        para_lP <- update_laplacePoisson(Y_laplacePoisson, X_laplacePoisson[1:t, , drop = FALSE], t, lambda, priors$beta_prior_poisson, num_cov)
        mu_laplacePoisson <- para_lP$mu_laplacePoisson
        var_laplacePoisson <- para_lP$variance

        para_z <- update_ZIP(Y_ZIP, X_ZIP[1:t, , drop = FALSE], t, lambda, priors$beta_prior_zip, priors$gamma_prior_zip, num_cov)
        mubeta_ZIP <- para_z$mubeta_ZIP
        mugamma_ZIP <- para_z$mugamma_ZIP
        var_beta_ZIP <- para_z$variance_beta
        var_gamma_ZIP <- para_z$variance_gamma

        para_zn <- update_ZINB(Y_ZINB, X_ZINB[1:t, , drop = FALSE], t, lambda, priors$beta_prior_zinb, priors$gamma_prior_zinb, num_cov)
        mubeta_ZINB <- para_zn$mubeta_ZINB
        mugamma_ZINB <- para_zn$mugamma_ZINB
        var_beta_ZINB <- para_zn$variance_beta
        var_gamma_ZINB <- para_zn$variance_gamma
      }
    }, error = function(e) {
      message(sprintf("Error for user %d in rep %d: %s", i, s, e$message))
    })
  }

  save(reward_normalNB, reward_laplacePoisson, reward_linearTSlog,
       reward_ZIP, reward_ZINB, reward_uniform, optimal_reward_all,
       file = file.path(out_dir, sprintf("real_data_sim_%s_%s_rep%d.RData", environment, regret_type, s)))
}

message(sprintf("Running real-data simulation: env=%s, prior=%s, reps=%d-%d, cores=%d",
                environment, prior_type, S_begin, S_end, cores))

mclapply(S_begin:S_end, evaluate_policy, mc.cores = cores)
message("Done.")
