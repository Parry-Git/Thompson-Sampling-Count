update_normalNB <- function(Y_normalNB, X_normalNB, alpha) {
  fit <- glm(Y_normalNB ~ -1 + X_normalNB, family = poisson("log"))
  mu_normalNB <- coef(fit)
  mu <- exp(X_normalNB %*% mu_normalNB)
  len <- length(Y_normalNB)

  iter <- 0
  made.changes <- TRUE
  max.iter <- 1000
  eps <- 0.0001
  r_normalNB <- theta.ml(Y_normalNB, mu, limit = 5, eps)

  while (made.changes && (iter < max.iter)) {
    loglik_beta <- function(mu_normalNB) {
      mu <- exp(X_normalNB %*% mu_normalNB)
      -sum(Y_normalNB * log(mu + (Y_normalNB == 0)) -
             (r_normalNB + Y_normalNB) * log(r_normalNB + mu))
    }
    loglik_r <- function(th, mu, y) {
      -sum(lgamma(th + y) - lgamma(th) - lgamma(y + 1) +
             th * log(th) - (th + y) * log(th + mu))
    }
    Df <- function(mu_normalNB) {
      mu <- exp(X_normalNB %*% mu_normalNB)
      W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
      -r_normalNB * (t(X_normalNB) %*% W %*% ((Y_normalNB - mu) / mu))
    }

    iter <- iter + 1
    made.changes <- FALSE
    mu <- exp(X_normalNB %*% mu_normalNB)
    W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
    I.fish <- r_normalNB * (t(X_normalNB) %*% W %*% X_normalNB)
    gradient <- Df(mu_normalNB)
    d <- -ginv(I.fish) %*% gradient
    a <- backtrack(mu_normalNB, d, loglik_beta, Df, al = 0.2, be = 0.8)
    beta0 <- mu_normalNB
    mu_normalNB <- mu_normalNB + a * d
    fit_r <- optimize(f = loglik_r, interval = c(1e-03, 100),
                      mu = exp(X_normalNB %*% mu_normalNB), y = Y_normalNB)
    r <- r_normalNB
    r_normalNB <- fit_r$minimum

    relative.change.beta <- max(abs(mu_normalNB - beta0))
    relative.change.r <- abs(r_normalNB - r)
    made.changes <- ((relative.change.beta > eps) | (relative.change.r > eps))
  }

  mu <- exp(X_normalNB %*% mu_normalNB)
  W <- diag(as.vector(mu / (r_normalNB + mu)), nrow = len)
  I.fish <- r_normalNB * t(X_normalNB) %*% W %*% X_normalNB
  variance <- ginv(I.fish)
  beta_normalNB <- mvrnorm(1, mu_normalNB, alpha * variance)
  return(list("beta_normalNB" = beta_normalNB, "mu_normalNB" = mu_normalNB,
              "variance" = variance))
}

update_laplacePoisson <- function(Y_laplacePoisson, X_laplacePoisson, alpha) {
  iter <- 0
  max.iter <- 1000
  eps <- 0.0001
  made.changes <- TRUE
  len <- length(Y_laplacePoisson)
  d <- ncol(X_laplacePoisson)
  mu_laplacePoisson <- rnorm(d, 0, 1)

  f <- function(b) {
    -sum(Y_laplacePoisson * (X_laplacePoisson %*% b) -
           exp(X_laplacePoisson %*% b))
  }
  Df <- function(b) {
    -t(X_laplacePoisson) %*% (Y_laplacePoisson - exp(X_laplacePoisson %*% b))
  }

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE
    H <- t(X_laplacePoisson) %*%
      diag(c(exp(X_laplacePoisson %*% mu_laplacePoisson)), nrow = len) %*%
      X_laplacePoisson

    d <- -ginv(H) %*% Df(mu_laplacePoisson)
    a <- backtrack(mu_laplacePoisson, d, f, Df, al = 0.2, be = 0.8)
    new.beta_t <- mu_laplacePoisson
    mu_laplacePoisson <- mu_laplacePoisson + a * d
    relative.change <- max(abs(new.beta_t - mu_laplacePoisson))
    made.changes <- (relative.change > eps)
  }

  if (made.changes) {
    warning("Newton's method terminated before convergence")
  }
  H <- t(X_laplacePoisson) %*%
    diag(c(exp(X_laplacePoisson %*% mu_laplacePoisson)), nrow = len) %*%
    X_laplacePoisson
  variance <- ginv(H)
  beta_laplacePoisson <- mvrnorm(1, mu_laplacePoisson, alpha * variance)
  return(list("beta_laplacePoisson" = beta_laplacePoisson,
              "mu_laplacePoisson" = mu_laplacePoisson, "variance" = variance))
}

update_ZIP <- function(Y_ZIP, X_ZIP, alpha) {
  mubeta_ZIP <- coef(glm(Y_ZIP ~ X_ZIP - 1, family = poisson(link = "log")))
  len <- length(Y_ZIP)
  made.changes <- TRUE
  max.iter <- 1000
  iter <- 0
  eps <- 0.0001
  mugamma_ZIP <- mubeta_ZIP

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE

    z_k <- 1 / (1 + exp(-X_ZIP %*% mugamma_ZIP - exp(X_ZIP %*% mubeta_ZIP)))
    z_k[Y_ZIP > 0] <- 0

    fit2 <- glm(z_k ~ X_ZIP - 1, family = quasibinomial(link = "logit"))
    gam_k <- mugamma_ZIP
    mugamma_ZIP <- coef(fit2)
    variance2 <- vcov(fit2)

    f <- function(b) {
      -sum((1 - z_k) * (Y_ZIP * (X_ZIP %*% b) - exp(X_ZIP %*% b)))
    }
    Df <- function(b) {
      -t(X_ZIP) %*% ((1 - z_k) * (Y_ZIP - exp(X_ZIP %*% b)))
    }

    H <- t(X_ZIP) %*% diag(c(exp(X_ZIP %*% mubeta_ZIP)), nrow = len) %*% X_ZIP

    d <- -ginv(H) %*% Df(mubeta_ZIP)
    a <- backtrack(mubeta_ZIP, d, f, Df, al = 0.2, be = 0.8)
    new.beta_k <- mubeta_ZIP
    mubeta_ZIP <- mubeta_ZIP + a * d

    relative.change.beta <- max(abs(new.beta_k - mubeta_ZIP))
    relative.change.gam <- max(abs(gam_k - mugamma_ZIP))
    made.changes <- ((relative.change.beta > eps) | (relative.change.gam > eps))
  }

  H <- t(X_ZIP) %*%
    diag(c((1 - z_k) * exp(X_ZIP %*% mubeta_ZIP)), nrow = len) %*% X_ZIP
  variance1 <- ginv(H)
  beta_ZIP <- mvrnorm(1, mubeta_ZIP, alpha * variance1)
  gamma_ZIP <- mvrnorm(1, mugamma_ZIP, alpha * variance2)

  return(list("beta_ZIP" = beta_ZIP, "gamma_ZIP" = gamma_ZIP,
              "mubeta_ZIP" = mubeta_ZIP, "mugamma_ZIP" = mugamma_ZIP))
}

update_ZINB <- function(Y_ZINB, X_ZINB, alpha) {
  fit <- glm(Y_ZINB ~ X_ZINB - 1, family = poisson(link = "log"))
  mubeta_ZINB <- coef(fit)
  mu <- exp(X_ZINB %*% mubeta_ZINB)
  n <- length(Y_ZINB)

  made.changes <- TRUE
  max.iter <- 1000
  iter <- 0
  eps <- 0.0001
  r_ZINB <- theta.ml(Y_ZINB, mu, limit = 5, eps)
  mugamma_ZINB <- mubeta_ZINB

  while (made.changes && (iter < max.iter)) {
    iter <- iter + 1
    made.changes <- FALSE

    z_k <- 1 / (1 + exp(-X_ZINB %*% mugamma_ZINB) *
                   (r_ZINB / (r_ZINB + exp(X_ZINB %*% mubeta_ZINB)))^r_ZINB)
    z_k[Y_ZINB > 0] <- 0

    fit2 <- glm(z_k ~ X_ZINB - 1, family = quasibinomial(link = "logit"))
    gam_k <- mugamma_ZINB
    mugamma_ZINB <- coef(fit2)
    variance2 <- vcov(fit2)

    loglik_beta <- function(mubeta_ZINB) {
      -sum((1 - z_k) * (Y_ZINB * log(exp(X_ZINB %*% mubeta_ZINB) + (Y_ZINB == 0)) -
                           (r_ZINB + Y_ZINB) * log(r_ZINB + exp(X_ZINB %*% mubeta_ZINB))))
    }
    loglik_r <- function(th, mu, y) {
      -sum((1 - z_k) * (lgamma(th + y) - lgamma(th) - lgamma(y + 1) +
                           th * log(th) - (th + y) * log(th + mu)))
    }
    Df <- function(b) {
      -r_ZINB * t(X_ZINB) %*% W %*%
        ((1 - z_k) * (Y_ZINB - exp(X_ZINB %*% b)) / exp(X_ZINB %*% b))
    }
    mu <- exp(X_ZINB %*% mubeta_ZINB)
    W <- diag(as.vector(mu / (r_ZINB + mu)), nrow = n)
    I.fish <- r_ZINB * t(X_ZINB) %*% W %*% X_ZINB
    gradient <- Df(mubeta_ZINB)
    beta_k <- mubeta_ZINB
    d <- -ginv(I.fish) %*% gradient
    a <- backtrack(mubeta_ZINB, d, loglik_beta, Df, al = 0.2, be = 0.8)
    mubeta_ZINB <- mubeta_ZINB + a * d
    fit_r <- optimize(f = loglik_r, interval = c(1e-03, 100),
                      mu = exp(X_ZINB %*% mubeta_ZINB), y = Y_ZINB)
    r <- r_ZINB
    r_ZINB <- fit_r$minimum

    relative.change.beta <- max(abs(mubeta_ZINB - beta_k))
    relative.change.gam <- max(abs(mugamma_ZINB - gam_k))
    relative.change.r <- abs(r_ZINB - r)
    made.changes <- ((relative.change.beta > eps) | (relative.change.gam > eps) |
                       (relative.change.r > eps))
  }

  mu <- exp(X_ZINB %*% mubeta_ZINB)
  W <- diag(as.vector((1 - z_k) * mu / (r_ZINB + mu)), nrow = length(Y_ZINB))
  I.fish <- r_ZINB * t(X_ZINB) %*% W %*% X_ZINB
  variance1 <- ginv(I.fish)

  beta_ZINB <- mvrnorm(1, mubeta_ZINB, alpha * variance1)
  gamma_ZINB <- mvrnorm(1, mugamma_ZINB, alpha * variance2)
  return(list("beta_ZINB" = beta_ZINB, "gamma_ZINB" = gamma_ZINB,
              "mubeta_ZINB" = mubeta_ZINB, "mugamma_ZINB" = mugamma_ZINB))
}

update_linearTS <- function(Y_linearTS, X_linearTS, b_t, B_t, alpha) {
  B_t <- B_t + t(X_linearTS) %*% X_linearTS
  b_t <- b_t + t(X_linearTS) %*% Y_linearTS
  mu_linearTS <- ginv(B_t) %*% b_t
  variance <- ginv(B_t)
  beta_linearTS <- mvrnorm(1, mu_linearTS, alpha * variance)
  return(list("beta_linearTS" = beta_linearTS, "b_t" = b_t,
              "B_t" = B_t, "mu_linearTS" = mu_linearTS))
}

update_algorithm <- function(dist = c("Negative Binomial", "Poisson", "Linear TS",
                                      "ZIP", "ZINB"),
                             Y_dist, X_dist, alpha_dist = 1,
                             Bt = NULL, bt = NULL) {
  if (dist == "Negative Binomial") {
    out <- update_normalNB(Y_normalNB = Y_dist, X_normalNB = X_dist, alpha = alpha_dist)
  } else if (dist == "Poisson") {
    out <- update_laplacePoisson(Y_laplacePoisson = Y_dist, X_laplacePoisson = X_dist,
                                alpha = alpha_dist)
  } else if (dist == "ZIP") {
    out <- update_ZIP(Y_ZIP = Y_dist, X_ZIP = X_dist, alpha = alpha_dist)
  } else if (dist == "ZINB") {
    out <- update_ZINB(Y_ZINB = Y_dist, X_ZINB = X_dist, alpha = alpha_dist)
  } else {
    out <- update_linearTS(Y_linearTS = Y_dist, X_linearTS = X_dist,
                           b_t = bt, B_t = Bt, alpha = alpha_dist)
  }
  return(out)
}
