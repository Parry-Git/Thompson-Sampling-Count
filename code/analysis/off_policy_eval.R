#!/usr/bin/env Rscript
#
# Off-policy evaluation using Self-Normalized Inverse Probability Weighting (SNIPW).
# Section 7, Figure 6: Estimates average reward under each TS policy using real MRT data.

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
prior_type <- get_arg("prior", "historical")
S_begin <- as_int_arg("begin", 1)
S_end <- as_int_arg("end", 20)
cores <- max(1L, as_int_arg("cores", 1))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

num_cov <- 7
T0 <- as_int_arg("T", 30)
K <- 2
N <- as_int_arg("N", 100)
alpha <- 1
lambda <- 1
p_min <- 0.01
p_max <- 0.99

dataset <- readRDS(file.path(data_dir, "derived", "data_drinkless.rds"))
id <- unique(dataset$ID)

if (prior_type == "non-informative") {
  beta_prior_normal <- beta_prior_normal_nolog <- rep(0, num_cov)
  beta_prior_poisson <- beta_prior_nb <- rep(0, num_cov)
  beta_prior_zip <- beta_prior_zinb <- rep(0, num_cov)
  gamma_prior_zip <- gamma_prior_zinb <- rep(0, num_cov)
} else {
  beta_prior_normal <- readRDS(file.path(out_dir, "beta_prior_normal.rds"))
  beta_prior_normal_nolog <- readRDS(file.path(out_dir, "beta_prior_normal_nolog.rds"))
  beta_prior_poisson <- readRDS(file.path(out_dir, "beta_prior_poisson.rds"))
  beta_prior_nb <- readRDS(file.path(out_dir, "beta_prior_negbin.rds"))
  bpz <- readRDS(file.path(out_dir, "beta_prior_zip.rds"))
  gamma_prior_zip <- bpz[grepl("^b_zi_", names(bpz))]
  beta_prior_zip <- bpz[!grepl("^b_zi_", names(bpz))]
  bpzn <- readRDS(file.path(out_dir, "beta_prior_zinb.rds"))
  gamma_prior_zinb <- bpzn[grepl("^b_zi_", names(bpzn))]
  beta_prior_zinb <- bpzn[!grepl("^b_zi_", names(bpzn))]
}

est_average_reward <- function(s) {
  set.seed(123 + s)
  prob_normalNB <- prob_laplacePoisson <- matrix(nrow = N, ncol = T0)
  prob_linearTSlog <- prob_linearTS <- matrix(nrow = N, ncol = T0)
  prob_ZIP <- prob_ZINB <- matrix(nrow = N, ncol = T0)
  prob_uniform <- matrix(0.6, nrow = N, ncol = T0)

  random_users <- sample(1:N, N, replace = TRUE)
  id_s <- id[random_users]
  outcome <- NULL

  for (i in seq_len(N)) {
    tryCatch({
      b_linearTS <- b_linearTSlog <- rep(0, num_cov)
      B_linearTS <- B_linearTSlog <- diag(1, nrow = num_cov)
      mu_linearTSlog <- beta_prior_normal
      mu_linearTS <- beta_prior_normal_nolog
      mu_normalNB <- beta_prior_nb
      mu_laplacePoisson <- beta_prior_poisson
      mubeta_ZIP <- beta_prior_zip
      mubeta_ZINB <- beta_prior_zinb
      mugamma_ZIP <- gamma_prior_zip
      mugamma_ZINB <- gamma_prior_zinb

      var_linearTS <- var_linearTSlog <- diag(1, nrow = num_cov)
      var_normalNB <- var_laplacePoisson <- diag(1, nrow = num_cov)
      var_beta_ZIP <- var_beta_ZINB <- diag(1, nrow = num_cov)
      var_gamma_ZIP <- var_gamma_ZINB <- diag(1, nrow = num_cov)

      Y_normalNB <- Y_laplacePoisson <- Y_ZIP <- Y_ZINB <- NULL
      X_normalNB <- X_laplacePoisson <- X_ZIP <- X_ZINB <- NULL

      dataset_i <- dataset[dataset$ID == id_s[i], ]
      context_i <- dataset_i[, c("age", "gender", "AUDIT_score")]
      outcome <- c(outcome, dataset_i$number_of_screen1)

      for (t in seq_len(T0)) {
        X_linearTS <- Y_linearTS <- X_linearTSlog <- Y_linearTSlog <- NULL

        context_it <- as.numeric(context_i[1, ])
        arm_m <- matrix(c(1, 0, 1, 1), nrow = 2, ncol = 2, byrow = TRUE)
        context_it_matrix <- matrix(rep(context_it, 2), nrow = 2, byrow = TRUE)
        t_normalize <- 2 * ((t - 1) / (T0 - 1)) - 1
        context <- cbind(arm_m[, 1], t_normalize, context_it_matrix, arm_m[, 2], arm_m[, 2] * t_normalize)

        sel_nNB <- apply_normalNB(context, mu_normalNB, var_normalNB, alpha, p_min, p_max)
        sel_lP <- apply_laplacePoisson(context, mu_laplacePoisson, var_laplacePoisson, alpha, p_min, p_max)
        sel_lTS <- apply_linearTS(context, mu_linearTS, var_linearTS, alpha, p_min, p_max)
        sel_lTSlog <- apply_linearTS(context, mu_linearTSlog, var_linearTSlog, alpha, p_min, p_max)
        sel_z <- apply_ZIP(context, mubeta_ZIP, mugamma_ZIP, var_beta_ZIP, var_gamma_ZIP, alpha, p_min, p_max)
        sel_zn <- apply_ZINB(context, mubeta_ZINB, mugamma_ZINB, var_beta_ZINB, var_gamma_ZINB, alpha, p_min, p_max)

        arm_trial <- dataset_i$Notification[t] + 1

        prob_normalNB[i, t] <- sel_nNB$prob
        if (arm_trial == sel_nNB$arm) {
          Y_normalNB <- c(Y_normalNB, dataset_i$number_of_screen1[t])
          X_normalNB <- rbind(X_normalNB, context[sel_nNB$arm, ])
        }

        prob_laplacePoisson[i, t] <- sel_lP$prob
        if (arm_trial == sel_lP$arm) {
          Y_laplacePoisson <- c(Y_laplacePoisson, dataset_i$number_of_screen1[t])
          X_laplacePoisson <- rbind(X_laplacePoisson, context[sel_lP$arm, ])
        }

        prob_linearTSlog[i, t] <- sel_lTSlog$prob
        if (arm_trial == sel_lTSlog$arm) {
          Y_linearTSlog <- log(dataset_i$number_of_screen1[t] + 0.1)
          X_linearTSlog <- context[sel_lTSlog$arm, , drop = FALSE]
        }

        prob_linearTS[i, t] <- sel_lTS$prob
        if (arm_trial == sel_lTS$arm) {
          Y_linearTS <- dataset_i$number_of_screen1[t]
          X_linearTS <- context[sel_lTS$arm, , drop = FALSE]
        }

        prob_ZIP[i, t] <- sel_z$prob
        if (arm_trial == sel_z$arm) {
          Y_ZIP <- c(Y_ZIP, dataset_i$number_of_screen1[t])
          X_ZIP <- rbind(X_ZIP, context[sel_z$arm, ])
        }

        prob_ZINB[i, t] <- sel_zn$prob
        if (arm_trial == sel_zn$arm) {
          Y_ZINB <- c(Y_ZINB, dataset_i$number_of_screen1[t])
          X_ZINB <- rbind(X_ZINB, context[sel_zn$arm, ])
        }

        if (length(Y_linearTSlog) != 0) {
          p_lTSlog <- update_linearTS(Y_linearTSlog, X_linearTSlog, b_linearTSlog, B_linearTSlog, num_cov, lambda, beta_prior_normal)
          b_linearTSlog <- p_lTSlog$b_t; B_linearTSlog <- p_lTSlog$B_t
          mu_linearTSlog <- p_lTSlog$mu_linearTS; var_linearTSlog <- p_lTSlog$variance
        }
        if (length(Y_linearTS) != 0) {
          p_lTS <- update_linearTS(Y_linearTS, X_linearTS, b_linearTS, B_linearTS, num_cov, lambda, beta_prior_normal_nolog)
          b_linearTS <- p_lTS$b_t; B_linearTS <- p_lTS$B_t
          mu_linearTS <- p_lTS$mu_linearTS; var_linearTS <- p_lTS$variance
        }
        if (length(Y_normalNB) != 0) {
          p_nNB <- update_normalNB(Y_normalNB, X_normalNB, t, lambda, beta_prior_nb, num_cov)
          mu_normalNB <- p_nNB$mu_normalNB; var_normalNB <- p_nNB$variance
        }
        if (length(Y_laplacePoisson) != 0) {
          p_lP <- update_laplacePoisson(Y_laplacePoisson, X_laplacePoisson, t, lambda, beta_prior_poisson, num_cov)
          mu_laplacePoisson <- p_lP$mu_laplacePoisson; var_laplacePoisson <- p_lP$variance
        }
        if (length(Y_ZIP) != 0) {
          p_z <- update_ZIP(Y_ZIP, X_ZIP, t, lambda, beta_prior_zip, gamma_prior_zip, num_cov)
          mubeta_ZIP <- p_z$mubeta_ZIP; mugamma_ZIP <- p_z$mugamma_ZIP
          var_beta_ZIP <- p_z$variance_beta; var_gamma_ZIP <- p_z$variance_gamma
        }
        if (length(Y_ZINB) != 0) {
          p_zn <- update_ZINB(Y_ZINB, X_ZINB, t, lambda, beta_prior_zinb, gamma_prior_zinb, num_cov)
          mubeta_ZINB <- p_zn$mubeta_ZINB; mugamma_ZINB <- p_zn$mugamma_ZINB
          var_beta_ZINB <- p_zn$variance_beta; var_gamma_ZINB <- p_zn$variance_gamma
        }
      }
    }, error = function(e) {
      message(sprintf("Error for user %d in rep %d: %s", i, s, e$message))
    })
  }

  est_reward_each_user <- function(prob_i, reward_i) {
    numerator <- denominator <- 0
    for (t in seq_len(T0)) {
      if (!is.na(prob_i[t])) {
        numerator <- numerator + prob_i[t] * reward_i[t]
        denominator <- denominator + prob_i[t]
      }
    }
    if (denominator != 0) numerator / denominator else 0
  }

  est_reward_all <- function(prob, reward) {
    er <- 0
    for (i in seq_len(N)) er <- er + est_reward_each_user(prob[i, ], reward[i, ])
    er / N
  }

  reward <- matrix(outcome, nrow = N, ncol = T0, byrow = TRUE)
  est_reward_normalNB <- est_reward_all(prob_normalNB, reward)
  est_reward_laplacePoisson <- est_reward_all(prob_laplacePoisson, reward)
  est_reward_linearTSlog <- est_reward_all(prob_linearTSlog, reward)
  est_reward_linearTS <- est_reward_all(prob_linearTS, reward)
  est_reward_ZIP <- est_reward_all(prob_ZIP, reward)
  est_reward_ZINB <- est_reward_all(prob_ZINB, reward)
  est_reward_uniform <- est_reward_all(prob_uniform, reward)

  save(est_reward_normalNB, est_reward_laplacePoisson, est_reward_linearTSlog,
       est_reward_ZIP, est_reward_ZINB, est_reward_linearTS, est_reward_uniform,
       prob_normalNB, prob_laplacePoisson, prob_linearTSlog, prob_ZIP, prob_ZINB,
       file = file.path(out_dir, sprintf("off_policy_eval_rep%d.RData", s)))
}

message(sprintf("Running off-policy evaluation: prior=%s, reps=%d-%d, cores=%d",
                prior_type, S_begin, S_end, cores))
mclapply(S_begin:S_end, est_average_reward, mc.cores = cores)
message("Done.")
