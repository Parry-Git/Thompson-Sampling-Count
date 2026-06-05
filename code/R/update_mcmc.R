suppressPackageStartupMessages({
  library(brms)
})

update_normalNB_mcmc <- function(Y, X) {
  priors <- c(prior(normal(0, 1), class = "b"))
  num_cov <- ncol(X)
  data <- data.frame(Y = Y, X)
  colnames(data) <- c("Y", paste0("X", seq_len(num_cov)))
  fml <- as.formula(paste("Y ~", paste(paste0("X", seq_len(num_cov)), collapse = " + "), "- 1"))
  model <- bf(fml)
  fit <- brm(model, data = data, family = negbinomial(), prior = priors,
             iter = 500, warmup = 250, chains = 4, seed = 123,
             control = list(adapt_delta = 0.99), refresh = 0)
  posterior_samples <- as_draws_matrix(fit, variable = "^b_", regex = TRUE)
  beta <- posterior_samples[sample(nrow(posterior_samples), 1), ]
  list(beta_normalNB_mcmc = as.vector(beta))
}

update_laplacePoisson_mcmc <- function(Y, X) {
  priors <- c(prior(normal(0, 1), class = "b"))
  num_cov <- ncol(X)
  data <- data.frame(Y = Y, X)
  colnames(data) <- c("Y", paste0("X", seq_len(num_cov)))
  fml <- as.formula(paste("Y ~", paste(paste0("X", seq_len(num_cov)), collapse = " + "), "- 1"))
  model <- bf(fml)
  fit <- brm(model, data = data, family = poisson(), prior = priors,
             iter = 500, warmup = 250, chains = 4, seed = 123,
             control = list(adapt_delta = 0.99), refresh = 0)
  posterior_samples <- as_draws_matrix(fit, variable = "^b_", regex = TRUE)
  beta <- posterior_samples[sample(nrow(posterior_samples), 1), ]
  list(beta_laplacePoisson_mcmc = as.vector(beta))
}

update_zip_mcmc <- function(Y, X) {
  num_cov <- ncol(X)
  priors <- c(
    prior(normal(0, 1), class = "b"),
    prior(normal(0, 1), class = "b", dpar = "zi")
  )
  data <- data.frame(Y = Y, X)
  colnames(data) <- c("Y", paste0("X", seq_len(num_cov)))
  covars <- paste(paste0("X", seq_len(num_cov)), collapse = " + ")
  fml_count <- as.formula(paste("Y ~", covars, "- 1"))
  fml_zi <- as.formula(paste("~", covars, "- 1"))
  model <- bf(fml_count, zi = fml_zi)
  fit <- brm(model, data = data, family = zero_inflated_poisson(), prior = priors,
             iter = 500, warmup = 250, chains = 4, seed = 123,
             control = list(adapt_delta = 0.99), refresh = 0)
  posterior_samples <- as_draws_matrix(fit, variable = "^b_", regex = TRUE)
  row <- posterior_samples[sample(nrow(posterior_samples), 1), ]
  col_names <- colnames(posterior_samples)
  zi_idx <- grepl("^b_zi_", col_names)
  beta <- as.vector(row[!zi_idx])
  gamma <- as.vector(row[zi_idx])
  list(beta_zip_mcmc = beta, gamma_zip_mcmc = gamma)
}

update_zinb_mcmc <- function(Y, X) {
  num_cov <- ncol(X)
  priors <- c(
    prior(normal(0, 1), class = "b"),
    prior(normal(0, 1), class = "b", dpar = "zi")
  )
  data <- data.frame(Y = Y, X)
  colnames(data) <- c("Y", paste0("X", seq_len(num_cov)))
  covars <- paste(paste0("X", seq_len(num_cov)), collapse = " + ")
  fml_count <- as.formula(paste("Y ~", covars, "- 1"))
  fml_zi <- as.formula(paste("~", covars, "- 1"))
  model <- bf(fml_count, zi = fml_zi)
  fit <- brm(model, data = data, family = zero_inflated_negbinomial(), prior = priors,
             iter = 500, warmup = 250, chains = 4, seed = 123,
             control = list(adapt_delta = 0.99), refresh = 0)
  posterior_samples <- as_draws_matrix(fit, variable = "^b_", regex = TRUE)
  row <- posterior_samples[sample(nrow(posterior_samples), 1), ]
  col_names <- colnames(posterior_samples)
  zi_idx <- grepl("^b_zi_", col_names)
  beta <- as.vector(row[!zi_idx])
  gamma <- as.vector(row[zi_idx])
  list(beta_zinb_mcmc = beta, gamma_zinb_mcmc = gamma)
}
