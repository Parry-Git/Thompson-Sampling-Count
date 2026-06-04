#!/usr/bin/env Rscript
#
# Install/check required R packages for the TS-Count bandit project.

cat("R version:", R.version.string, "\n")

required_packages <- c(
  "MASS",          # mvrnorm, ginv, theta.ml, glm.nb
  "matrixStats",   # matrix utilities
  "ggplot2",       # plotting
  "parallel",      # mclapply
  "fastDummies",   # dummy variable encoding for data analysis
  "patchwork",     # multi-panel figure layout
  "cowplot",       # get_legend for shared legends
  "rootSolve",     # multiroot for EMEE estimator
  "dplyr"          # data manipulation
)

analysis_packages <- c(
  "brms",          # Bayesian regression for environment building / priors
  "doParallel",    # parallel foreach for ZINB fitting
  "foreach"        # foreach loops
)

install_if_missing <- function(pkgs, label = "core") {
  missing <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
  if (length(missing) > 0) {
    cat(sprintf("Installing %d missing %s package(s): %s\n", length(missing), label, paste(missing, collapse = ", ")))
    install.packages(missing, repos = "https://cloud.r-project.org")
  } else {
    cat(sprintf("All %s packages are installed.\n", label))
  }
}

install_if_missing(required_packages, "core")

cat("\nAnalysis packages (brms, doParallel, foreach) are needed for Section 7 data analysis.\n")
cat("Install them? These are large and take time to compile. [y/N]: ")
if (interactive()) {
  ans <- readline()
  if (tolower(trimws(ans)) == "y") {
    install_if_missing(analysis_packages, "analysis")
  } else {
    cat("Skipped.\n")
  }
} else {
  args <- commandArgs(trailingOnly = TRUE)
  if ("--all" %in% args) {
    install_if_missing(analysis_packages, "analysis")
  } else {
    cat("Run with --all to install analysis packages non-interactively.\n")
  }
}

cat("\nPackage check:\n")
all_pkgs <- c(required_packages, analysis_packages)
for (pkg in all_pkgs) {
  ok <- requireNamespace(pkg, quietly = TRUE)
  cat(sprintf("  %-15s %s\n", pkg, if (ok) "OK" else "MISSING"))
}
cat("Done.\n")
