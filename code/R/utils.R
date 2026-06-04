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
