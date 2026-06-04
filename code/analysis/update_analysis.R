library(MASS)
library(stats)

backtrack <- function(x, dx, f, Df, al = 0.2, be = 0.6) {
  t <- 1
  g <- Df(x)
  u <- al * (t(g) %*% dx)
  k <- 1
  repeat {
    if (f(x + t * dx) <= f(x) + t * u) break
    t <- be * t
    k <- k + 1
  }
  return(t)
}

update_normalNB <- function(Y, X, t, lambda, beta_prior, num_cov) {
  mu_normalNB <- rep(0, num_cov)
  len <- length(Y)

  iter <- 0
  made.changes <- TRUE
  max.iter <- 1000
  eps <- 0.0001
  r_normalNB <- 1

  loglik_beta <- function(mu_normalNB) {
    mu <- exp(X %*% mu_normalNB)
    -sum(Y * log(mu + (Y == 0)) - (r_normalNB + Y) * log(r_normalNB + mu)) +
      lambda * sum((mu_normalNB - beta_prior)^2) / 2
  }

  loglik_r <- function(r) {
    mu <- exp(X %*% mu_normalNB)
    -sum(lgamma(r + Y) - lgamma(r) - lgamma(Y + 1) + r * log(r) - (r + Y) * log(r + mu))
  }

  Df <- function(mu_normalNB) {
    mu <- exp(X %*% mu_normalNB)
    W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
    -r_normalNB * (t(X) %*% W %*% ((Y - mu) / mu)) + lambda * (mu_normalNB - beta_prior)
  }

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE

    mu <- exp(X %*% mu_normalNB)
    W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
    I.fish <- r_normalNB * (t(X) %*% W %*% X) + lambda * diag(nrow = num_cov)

    gradient <- Df(mu_normalNB)
    d <- -ginv(I.fish) %*% gradient
    a <- backtrack(mu_normalNB, d, loglik_beta, Df, al = 0.2, be = 0.8)
    beta0 <- mu_normalNB
    mu_normalNB <- mu_normalNB + a * d

    fit_r <- optimize(f = loglik_r, interval = c(1e-03, 100))
    r0 <- r_normalNB
    r_normalNB <- fit_r$minimum

    relative.change.beta <- max(abs(mu_normalNB - beta0))
    relative.change.r <- abs(r_normalNB - r0)
    made.changes <- ((relative.change.beta > eps) | (relative.change.r > eps))
  }

  mu <- exp(X %*% mu_normalNB)
  W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
  I.fish <- r_normalNB * t(X) %*% W %*% X + lambda * diag(nrow = num_cov)
  variance <- ginv(I.fish)

  list(mu_normalNB = mu_normalNB, variance = variance)
}

update_laplacePoisson <- function(Y, X, t, lambda, beta_prior, num_cov) {
  iter <- 0
  max.iter <- 1000
  eps <- 0.0001
  made.changes <- TRUE
  len <- length(Y)
  mu_laplacePoisson <- rep(0, num_cov)

  f <- function(b) {
    -sum(Y * (X %*% b) - exp(X %*% b)) + lambda * sum((b - beta_prior)^2) / 2
  }
  Df <- function(b) {
    -t(X) %*% (Y - exp(X %*% b)) + lambda * (b - beta_prior)
  }

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE
    I.fish <- t(X) %*% diag(c(exp(X %*% mu_laplacePoisson)), nrow = len) %*% X +
      lambda * diag(nrow = num_cov)
    d <- -ginv(I.fish) %*% Df(mu_laplacePoisson)
    a <- backtrack(mu_laplacePoisson, d, f, Df, al = 0.2, be = 0.8)
    beta0 <- mu_laplacePoisson
    mu_laplacePoisson <- mu_laplacePoisson + a * d
    relative.change <- max(abs(beta0 - mu_laplacePoisson))
    made.changes <- (relative.change > eps)
  }

  I.fish <- t(X) %*% diag(c(exp(X %*% mu_laplacePoisson)), nrow = len) %*% X +
    lambda * diag(nrow = num_cov)
  variance <- ginv(I.fish)
  list(mu_laplacePoisson = mu_laplacePoisson, variance = variance)
}

update_ZIP <- function(Y, X, t, lambda, beta_prior, gamma_prior, num_cov) {
  mubeta_ZIP <- rep(0, num_cov)
  mugamma_ZIP <- rep(0, num_cov)
  len <- length(Y)

  made.changes <- TRUE
  max.iter <- 1000
  iter <- 0
  eps <- 0.0001

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE

    z_k <- 1 / (1 + exp(-X %*% mugamma_ZIP - exp(X %*% mubeta_ZIP)))
    z_k[Y > 0] <- 0

    loglik_gamma <- function(g) {
      -sum(z_k * (X %*% g)) + sum(log(1 + exp(X %*% g))) + lambda * sum((g - gamma_prior)^2) / 2
    }
    grad_gamma <- function(g) {
      t(X) %*% (-z_k + exp(X %*% g) / (1 + exp(X %*% g))) + lambda * (g - gamma_prior)
    }

    mu <- exp(X %*% mugamma_ZIP)
    W <- diag(c(mu / (1 + mu)^2), nrow = len)
    I.fish.gamma <- t(X) %*% W %*% X + lambda * diag(nrow = num_cov)
    d.gamma <- -ginv(I.fish.gamma) %*% grad_gamma(mugamma_ZIP)
    a.gamma <- backtrack(mugamma_ZIP, d.gamma, loglik_gamma, grad_gamma, al = 0.2, be = 0.8)
    gamma0 <- mugamma_ZIP
    mugamma_ZIP <- mugamma_ZIP + a.gamma * d.gamma

    loglik_beta <- function(b) {
      -sum((1 - z_k) * (Y * (X %*% b) - exp(X %*% b))) + lambda * sum((b - beta_prior)^2) / 2
    }
    grad_beta <- function(b) {
      -t(X) %*% ((1 - z_k) * (Y - exp(X %*% b))) + lambda * (b - beta_prior)
    }

    mu <- exp(X %*% mubeta_ZIP)
    I.fish.beta <- t(X) %*% diag(c((1 - z_k) * mu), nrow = len) %*% X +
      lambda * diag(nrow = num_cov)
    d.beta <- -ginv(I.fish.beta) %*% grad_beta(mubeta_ZIP)
    a.beta <- backtrack(mubeta_ZIP, d.beta, loglik_beta, grad_beta, al = 0.2, be = 0.8)
    beta0 <- mubeta_ZIP
    mubeta_ZIP <- mubeta_ZIP + a.beta * d.beta

    relative.change.beta <- max(abs(beta0 - mubeta_ZIP))
    relative.change.gam <- max(abs(gamma0 - mugamma_ZIP))
    made.changes <- ((relative.change.beta > eps) | (relative.change.gam > eps))
  }

  mu <- exp(X %*% mugamma_ZIP)
  W <- diag(c(mu / (1 + mu)^2), nrow = len)
  I.fish <- t(X) %*% W %*% X + lambda * diag(nrow = num_cov)
  variance_gamma <- ginv(I.fish)

  mu <- exp(X %*% mubeta_ZIP)
  I.fish <- t(X) %*% diag(c((1 - z_k) * mu), nrow = len) %*% X +
    lambda * diag(nrow = num_cov)
  variance_beta <- ginv(I.fish)

  list(mubeta_ZIP = mubeta_ZIP, mugamma_ZIP = mugamma_ZIP,
       variance_beta = variance_beta, variance_gamma = variance_gamma)
}

update_ZINB <- function(Y, X, t, lambda, beta_prior, gamma_prior, num_cov) {
  mubeta_ZINB <- rep(0, num_cov)
  mugamma_ZINB <- rep(0, num_cov)
  len <- length(Y)

  made.changes <- TRUE
  max.iter <- 1000
  iter <- 0
  eps <- 0.0001
  r_ZINB <- 1

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE

    z_k <- 1 / (1 + exp(-X %*% mugamma_ZINB) * (r_ZINB / (r_ZINB + exp(X %*% mubeta_ZINB)))^r_ZINB)
    z_k[Y > 0] <- 0

    loglik_gamma <- function(g) {
      -sum(z_k * (X %*% g)) + sum(log(1 + exp(X %*% g))) + lambda * sum((g - gamma_prior)^2) / 2
    }
    grad_gamma <- function(g) {
      t(X) %*% (-z_k + exp(X %*% g) / (1 + exp(X %*% g))) + lambda * (g - gamma_prior)
    }

    mu <- exp(X %*% mugamma_ZINB)
    W <- diag(c(mu / (1 + mu)^2), nrow = len)
    I.fish.gamma <- t(X) %*% W %*% X + lambda * diag(nrow = num_cov)
    d.gamma <- -ginv(I.fish.gamma) %*% grad_gamma(mugamma_ZINB)
    a.gamma <- backtrack(mugamma_ZINB, d.gamma, loglik_gamma, grad_gamma, al = 0.2, be = 0.8)
    gamma0 <- mugamma_ZINB
    mugamma_ZINB <- mugamma_ZINB + a.gamma * d.gamma

    loglik_beta <- function(b) {
      mu <- exp(X %*% b)
      -sum((1 - z_k) * (Y * log(mu) - (r_ZINB + Y) * log(r_ZINB + mu))) +
        lambda * sum((b - beta_prior)^2) / 2
    }
    grad_beta <- function(b) {
      mu <- exp(X %*% b)
      W <- diag(as.vector(mu / (r_ZINB + mu)), nrow = len)
      -r_ZINB * t(X) %*% W %*% ((1 - z_k) * (Y - exp(X %*% b)) / exp(X %*% b)) +
        lambda * (b - beta_prior)
    }

    mu <- exp(X %*% mubeta_ZINB)
    W <- diag(as.vector((1 - z_k) * mu / (r_ZINB + mu)), nrow = length(Y))
    I.fish.beta <- r_ZINB * t(X) %*% W %*% X + lambda * diag(num_cov)
    d.beta <- -ginv(I.fish.beta) %*% grad_beta(mubeta_ZINB)
    a.beta <- backtrack(mubeta_ZINB, d.beta, loglik_beta, grad_beta, al = 0.2, be = 0.8)
    beta0 <- mubeta_ZINB
    mubeta_ZINB <- mubeta_ZINB + a.beta * d.beta

    loglik_r <- function(r) {
      mu <- exp(X %*% mubeta_ZINB)
      -sum((1 - z_k) * (lgamma(r + Y) - lgamma(r) - lgamma(Y + 1) +
                           r * log(r) - (r + Y) * log(r + mu)))
    }
    result_r <- optimize(loglik_r, interval = c(1e-3, 100))
    r0 <- r_ZINB
    r_ZINB <- result_r$minimum

    relative.change.beta <- max(abs(mubeta_ZINB - beta0))
    relative.change.gam <- max(abs(mugamma_ZINB - gamma0))
    relative.change.r <- abs(r_ZINB - r0)
    made.changes <- ((relative.change.beta > eps) | (relative.change.gam > eps) |
                       (relative.change.r > eps))
  }

  mu <- exp(X %*% mugamma_ZINB)
  W <- diag(c(mu / (1 + mu)^2), nrow = len)
  I.fish <- t(X) %*% W %*% X + lambda * diag(num_cov)
  variance_gamma <- ginv(I.fish)

  mu <- exp(X %*% mubeta_ZINB)
  W <- diag(as.vector((1 - z_k) * mu / (r_ZINB + mu)), nrow = length(Y))
  I.fish <- r_ZINB * t(X) %*% W %*% X + lambda * diag(num_cov)
  variance_beta <- ginv(I.fish)

  list(mubeta_ZINB = mubeta_ZINB, mugamma_ZINB = mugamma_ZINB,
       variance_beta = variance_beta, variance_gamma = variance_gamma)
}

update_linearTS <- function(Y, X, b_t, B_t, num_cov, lambda, beta_prior) {
  I <- diag(num_cov)
  B_t <- B_t + t(X) %*% X + lambda * I
  b_t <- b_t + t(X) %*% Y + lambda * beta_prior
  mu_linearTS <- ginv(B_t) %*% b_t
  variance <- ginv(B_t)
  list(b_t = b_t, B_t = B_t, mu_linearTS = mu_linearTS, variance = variance)
}
