n_samples <- 10000

choose_arm_zero <- function(context, mubeta, mugamma, alpha, variance_beta, variance_gamma) {
  beta <- mvrnorm(1, mubeta, alpha * variance_beta)
  gamma <- mvrnorm(1, mugamma, alpha * variance_gamma)
  which.max((1 / (1 + exp(context %*% gamma))) * exp(context %*% beta))
}

apply_normalNB <- function(context, mu_normalNB, variance_normalNB, alpha, p_min, p_max) {
  diff <- matrix(context[1, ] - context[2, ], nrow = 1)
  prob <- max(p_min, min(p_max, pnorm(0, mean = diff %*% mu_normalNB,
                                      sd = diff %*% (alpha * variance_normalNB) %*% t(diff))))
  choice <- rbinom(1, 1, prob)
  arm <- ifelse(choice == 1, 2, 1)
  list(arm = arm, prob = prob)
}

apply_laplacePoisson <- function(context, mu_laplacePoisson, variance_laplacePoisson, alpha, p_min, p_max) {
  diff <- matrix(context[1, ] - context[2, ], nrow = 1)
  prob <- max(p_min, min(p_max, pnorm(0, mean = diff %*% mu_laplacePoisson,
                                      sd = diff %*% (alpha * variance_laplacePoisson) %*% t(diff))))
  choice <- rbinom(1, 1, prob)
  arm <- ifelse(choice == 1, 2, 1)
  list(arm = arm, prob = prob)
}

apply_linearTS <- function(context, mu_linearTS, variance_linearTS, alpha, p_min, p_max) {
  diff <- matrix(context[1, ] - context[2, ], nrow = 1)
  prob <- max(p_min, min(p_max, pnorm(0, mean = diff %*% mu_linearTS,
                                      sd = diff %*% (alpha * variance_linearTS) %*% t(diff))))
  choice <- rbinom(1, 1, prob)
  arm <- ifelse(choice == 1, 2, 1)
  list(arm = arm, prob = prob)
}

apply_ZIP <- function(context, mubeta_ZIP, mugamma_ZIP, variance_beta_ZIP, variance_gamma_ZIP, alpha, p_min, p_max) {
  chosen_arms <- replicate(n_samples, choose_arm_zero(context, mubeta_ZIP, mugamma_ZIP, alpha, variance_beta_ZIP, variance_gamma_ZIP))
  arm_freq <- as.data.frame(table(chosen_arms))
  prob <- max(p_min, min(p_max, arm_freq[arm_freq$chosen_arms == 2, 2] / n_samples))
  choice <- rbinom(1, 1, prob)
  arm <- ifelse(choice == 1, 2, 1)
  list(arm = arm, prob = prob)
}

apply_ZINB <- function(context, mubeta_ZINB, mugamma_ZINB, variance_beta_ZINB, variance_gamma_ZINB, alpha, p_min, p_max) {
  chosen_arms <- replicate(n_samples, choose_arm_zero(context, mubeta_ZINB, mugamma_ZINB, alpha, variance_beta_ZINB, variance_gamma_ZINB))
  arm_freq <- as.data.frame(table(chosen_arms))
  prob <- max(p_min, min(p_max, arm_freq[arm_freq$chosen_arms == 2, 2] / n_samples))
  choice <- rbinom(1, 1, prob)
  arm <- ifelse(choice == 1, 2, 1)
  list(arm = arm, prob = prob)
}
