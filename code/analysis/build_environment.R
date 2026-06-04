#!/usr/bin/env Rscript
#
# Build environment parameters and priors for the Drink Less MRT analysis.
# Part 1: Build per-user NB / ZINB environment parameters using brms MAP.
# Part 2: Form population-level priors from secondary arms (trialVersion != 2).

suppressPackageStartupMessages({
  library(MASS)
  library(dplyr)
  library(fastDummies)
  library(brms)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), args, value = TRUE)
  if (length(hit) == 0) return(default)
  sub(paste0("^--", name, "="), "", hit[[1]])
}

script_dir <- tryCatch({
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) dirname(normalizePath(sub("^--file=", "", file_arg)))
  else getwd()
}, error = function(e) getwd())
repo_root <- normalizePath(file.path(script_dir, "..", ".."))

data_dir <- get_arg("data", file.path(repo_root, "data"))
out_dir <- get_arg("output", file.path(repo_root, "output", "analysis"))
model_type <- get_arg("model", "NB")  # "NB" or "ZINB"
begin_user <- as.integer(get_arg("begin", 1))
end_user <- as.integer(get_arg("end", 50))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# --- Data preprocessing (shared across NB and ZINB) ---
preprocess_drinkless <- function(session_length_path) {
  session_modules <- readRDS(session_length_path)

  num_users <- length(unique(session_modules$ID))
  session_modules <- session_modules[session_modules$days_since_download != 0, ]
  num_days <- length(unique(session_modules$days_since_download))

  id <- unique(session_modules$ID)
  ID <- rep(id, each = num_days)
  Day <- rep(seq_len(num_days), num_users)

  number_of_screen1 <- c()
  yesterday_screen_view <- c()
  find_screen_number <- function(temp2) {
    temp2$screen_view <- format(as.POSIXct(temp2$screen_view), format = "%H:%M:%S")
    NROW(temp2[!is.na(temp2$screen_view) &
                 temp2$screen_view >= "20:00:00" &
                 temp2$screen_view <= "21:00:00", ])
  }

  for (i in seq_len(num_users)) {
    temp1 <- session_modules[session_modules$ID == id[i], ]
    for (j in seq_len(num_days)) {
      temp2 <- temp1[temp1$days_since_download == j, ]
      num_views <- find_screen_number(temp2)
      number_of_screen1[(i - 1) * num_days + j] <- num_views
      if (j < num_days) {
        yesterday_screen_view[(i - 1) * num_days + j + 1] <- num_views
      }
    }
  }
  yesterday_screen_view[is.na(yesterday_screen_view)] <- 0

  session_modules <- session_modules %>% distinct(ID, days_since_download, .keep_all = TRUE)
  Intervention <- session_modules$message
  levels(Intervention)[1] <- "No notification"
  levels(Intervention)[18] <- "Standard notification"
  levels(Intervention)[-c(1, 18)] <- "New notification"

  dataset <- data.frame(
    ID, Day, number_of_screen1, yesterday_screen_view, Intervention,
    gender = session_modules$gender,
    days_since_download = session_modules$days_since_download,
    AUDIT_score = session_modules$AUDIT_score,
    age = session_modules$age,
    employment_type = session_modules$employment_type
  )

  dataset <- dummy_cols(dataset, select_columns = c("Intervention", "employment_type"),
                        remove_first_dummy = TRUE)
  colnames(dataset)[colnames(dataset) == "Intervention_New notification"] <- "New_notification"
  colnames(dataset)[colnames(dataset) == "Intervention_Standard notification"] <- "Standard_notification"
  colnames(dataset)[colnames(dataset) == "employment_type_manual"] <- "Manual_employ"
  colnames(dataset)[colnames(dataset) == "employment_type_other"] <- "Other_employ"
  dataset$age <- as.numeric(scale(dataset$age))
  dataset$AUDIT_score <- as.numeric(scale(dataset$AUDIT_score))
  dataset$Notification <- dataset$New_notification + dataset$Standard_notification
  dataset$Day <- 2 * ((dataset$Day - min(dataset$Day)) / (max(dataset$Day) - min(dataset$Day))) - 1

  list(data = dataset, num_users = num_users, id = id)
}

# --- Part 1: Build per-user environment parameters ---
build_env_nb <- function(data, id, begin, end) {
  priors <- c(prior(normal(0, 1), class = "b"))
  beta_all <- list()

  for (i in begin:end) {
    message(sprintf("Fitting NB model for user %d/%d", i, end))
    data_user <- data[data$ID == id[i], ]
    nb_model <- bf(number_of_screen1 ~ Day + age + gender + yesterday_screen_view +
                     AUDIT_score + Notification + Notification:Day +
                     Notification:yesterday_screen_view)
    fit <- brm(formula = nb_model, data = data_user, family = negbinomial(),
               prior = priors, iter = 2000, warmup = 1000, chains = 4, cores = 4, seed = 123)
    post_summary <- posterior_summary(fit)
    beta_all[[i]] <- post_summary[grep("^b_", rownames(post_summary)), "Estimate"]
  }
  beta_all
}

build_env_zinb <- function(data, id, begin, end) {
  priors <- c(
    prior(normal(0, 1), class = "b"),
    prior(normal(0, 1), class = "b", dpar = "zi")
  )
  beta_all <- vector("list", length(id))
  gamma_all <- vector("list", length(id))

  for (i in begin:end) {
    message(sprintf("Fitting ZINB model for user %d/%d", i, end))
    data_user <- data[data$ID == id[i], ]
    zinb_model <- bf(
      number_of_screen1 ~ Day + age + gender + AUDIT_score +
        Notification + Notification:Day,
      zi = ~ Day + age + gender + AUDIT_score +
        Notification + Notification:Day
    )
    fit <- brm(formula = zinb_model, data = data_user,
               family = zero_inflated_negbinomial(),
               prior = priors, iter = 2000, warmup = 1000, chains = 4, cores = 4, seed = 123)
    post_summary <- posterior_summary(fit)
    beta_all[[i]] <- post_summary[grep("^b_", rownames(post_summary)), "Estimate"]
    gamma_all[[i]] <- post_summary[grep("^b_zi_", rownames(post_summary)), "Estimate"]
    rm(fit); gc()
  }
  list(beta_all = beta_all, gamma_all = gamma_all)
}

# --- Part 2: Form population-level priors from secondary arms ---
form_priors <- function(prior_data_path) {
  prior_data <- readRDS(prior_data_path)
  prior_data <- prior_data[prior_data$trialVersion != 2, ]
  prior_data <- prior_data[!is.na(prior_data$ID), ]
  num_users <- length(unique(prior_data$ID))

  prior_data$created_atDay <- as.Date(prior_data$created_at, "%d/%m/%Y %H:%M")
  prior_data$days_since_download <- difftime(prior_data$screen_viewed_atDAY,
                                             prior_data$created_atDay, units = "days")
  prior_data <- prior_data %>% group_by(ID, days_since_download)

  participants <- data.frame(ID = unique(prior_data$ID))
  days <- participants %>% slice(rep(1:n(), each = 30))
  days$days_since_download <- rep(1:30, times = nrow(participants))
  prior_data$days_since_download <- as.integer(prior_data$days_since_download)
  data <- left_join(days, prior_data, by = c("ID", "days_since_download"))

  find_screen_number <- function(temp2) {
    temp2$screen_view <- format(as.POSIXct(temp2$screen_view), format = "%H:%M:%S")
    NROW(temp2[!is.na(temp2$screen_view) &
                 temp2$screen_view >= "11:00:00" &
                 temp2$screen_view <= "12:00:00", ])
  }

  id <- unique(data$ID)
  num_days <- 30
  number_of_screen1 <- c()
  yesterday_screen_view <- c()

  for (i in seq_len(num_users)) {
    temp1 <- data[data$ID == id[i], ]
    for (j in seq_len(num_days)) {
      temp2 <- temp1[temp1$days_since_download == j, ]
      num_views <- find_screen_number(temp2)
      number_of_screen1[(i - 1) * num_days + j] <- num_views
      if (j < num_days) {
        yesterday_screen_view[(i - 1) * num_days + j + 1] <- num_views
      }
    }
  }
  yesterday_screen_view[is.na(yesterday_screen_view)] <- 0

  ID <- rep(unique(prior_data$ID), each = num_days)
  Day <- rep(seq_len(num_days), num_users)
  prior_data <- ungroup(prior_data)
  prior_data <- prior_data %>% distinct(ID, .keep_all = TRUE)
  age <- rep(prior_data$age, each = num_days)
  gender <- rep(prior_data$gender, each = num_days)
  trialVersion <- rep(prior_data$trialVersion, each = num_days)
  AUDIT_score <- rep(prior_data$AUDIT_score, each = num_days)

  data_use <- data.frame(ID, Day, number_of_screen1, yesterday_screen_view,
                         age, gender, trialVersion, AUDIT_score)
  data_use$age <- as.numeric(scale(data_use$age))
  data_use$AUDIT_score <- as.numeric(scale(data_use$AUDIT_score))
  data_use$Day <- 2 * ((data_use$Day - min(data_use$Day)) /
                          (max(data_use$Day) - min(data_use$Day))) - 1

  sing_prior <- c(prior(normal(0, 1), class = "b"))
  double_prior <- c(
    prior(normal(0, 1), class = "b"),
    prior(normal(0, 1), class = "b", dpar = "zi")
  )

  fit_and_extract <- function(formula, family, priors, data_use) {
    fit <- brm(formula = formula, data = data_use, family = family,
               prior = priors, iter = 2000, warmup = 1000, chains = 4, cores = 4, seed = 123)
    posterior_summary(fit)
  }

  results <- list()
  message("Fitting normal (log) model...")
  ps <- fit_and_extract(
    bf(log(number_of_screen1 + 0.1) ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    gaussian(link = "identity"), sing_prior, data_use)
  results$beta_prior_normal <- ps[grep("^b_", rownames(ps)), "Estimate"]

  message("Fitting normal (no log) model...")
  ps <- fit_and_extract(
    bf(number_of_screen1 ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    gaussian(link = "identity"), sing_prior, data_use)
  results$beta_prior_normal_nolog <- ps[grep("^b_", rownames(ps)), "Estimate"]

  message("Fitting Poisson model...")
  ps <- fit_and_extract(
    bf(number_of_screen1 ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    poisson(), sing_prior, data_use)
  results$beta_prior_poisson <- ps[grep("^b_", rownames(ps)), "Estimate"]

  message("Fitting NB model...")
  ps <- fit_and_extract(
    bf(number_of_screen1 ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    negbinomial(), sing_prior, data_use)
  results$beta_prior_negbin <- ps[grep("^b_", rownames(ps)), "Estimate"]

  message("Fitting ZIP model...")
  ps <- fit_and_extract(
    bf(number_of_screen1 ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day,
       zi = ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    zero_inflated_poisson(), double_prior, data_use)
  results$beta_prior_zip <- ps[grep("^b_", rownames(ps)), "Estimate"]

  message("Fitting ZINB model...")
  ps <- fit_and_extract(
    bf(number_of_screen1 ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day,
       zi = ~ Day + age + gender + AUDIT_score + trialVersion + trialVersion:Day),
    zero_inflated_negbinomial(), double_prior, data_use)
  results$beta_prior_zinb <- ps[grep("^b_", rownames(ps)), "Estimate"]

  results
}

# --- Main ---
mode <- get_arg("mode", "env")

if (mode == "env") {
  session_length_path <- file.path(data_dir, "derived", "session_length.rds")
  pp <- preprocess_drinkless(session_length_path)

  if (model_type == "NB") {
    beta_all <- build_env_nb(pp$data, pp$id, begin_user, end_user)
    saveRDS(beta_all, file.path(out_dir, sprintf("beta_all_nb_%d_%d.rds", begin_user, end_user)))
  } else if (model_type == "ZINB") {
    res <- build_env_zinb(pp$data, pp$id, begin_user, end_user)
    saveRDS(res$beta_all, file.path(out_dir, sprintf("beta_all_zinb_%d_%d.rds", begin_user, end_user)))
    saveRDS(res$gamma_all, file.path(out_dir, sprintf("gamma_all_zinb_%d_%d.rds", begin_user, end_user)))
  }

} else if (mode == "prior") {
  prior_data_path <- file.path(data_dir, "derived", "prior_data.rds")
  results <- form_priors(prior_data_path)
  for (nm in names(results)) {
    saveRDS(results[[nm]], file.path(out_dir, paste0(nm, ".rds")))
  }
}

message("Done.")
