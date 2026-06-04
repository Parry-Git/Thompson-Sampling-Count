apply_normalNB <- function(context, beta_normalNB) {
  rewards <- exp(context %*% beta_normalNB)
  arm <- which.max(rewards)
  return(arm)
}

apply_laplacePoisson <- function(context, beta_laplacePoisson) {
  rewards <- exp(context %*% beta_laplacePoisson)
  arm <- which.max(rewards)
  return(arm)
}

apply_linearTS <- function(context, beta_linearTS) {
  rewards <- exp(context %*% beta_linearTS)
  arm <- which.max(rewards)
  return(arm)
}

apply_ZIP <- function(context, beta_ZIP, gamma_ZIP) {
  zero <- exp(context %*% gamma_ZIP) / (1 + exp(context %*% gamma_ZIP))
  if (is.na(zero[1])) {
    zero <- 0
  }
  rewards <- exp(context %*% beta_ZIP) * (1 - zero)
  arm <- which.max(rewards)
  return(arm)
}

apply_ZINB <- function(context, beta_ZINB, gamma_ZINB) {
  zero <- exp(context %*% gamma_ZINB) / (1 + exp(context %*% gamma_ZINB))
  if (is.na(zero[1])) {
    zero <- 0
  }
  rewards <- exp(context %*% beta_ZINB) * (1 - zero)
  arm <- which.max(rewards)
  return(arm)
}
