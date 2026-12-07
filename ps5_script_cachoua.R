library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)


fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]


  Mean   = c(mean(y_train), mean(y_val))
  Mean

'''
2.1b. Compute the mean of the target variable (next month’s change in the unemployment rate) 
over the training sample and over the validation sample. (Hint: use y_train, y_val, and the function mean().) 
Are the means close to zero? What do these means tell you about the level of the unemployment rate over each sample?

The mean for both are close to zero with y_train at 0.002531646 and y_val at -0.005.
This indicates that the unemployment rate was relatively stable over both the training and validation periods, 
with only small changes on average from month to month. The slight positive mean in the training sample means theres
a small upward trend in unemployment during that time, while the slight negative mean in the validation sample contrarily shows
a small downward trend in unemployment during that period. 
'''
grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

'''
Which value of  is chosen for each method? Using the plot produced by the code above,
explain what happens to the validation RMSE when  is very large and when it is very small.
Why does each end of the plot forecast poorly?

The validation sample picks λ ≈ 0.0126 for the lasso and λ ≈ 0.287 for ridge.
When λ is very large, the penalty pushes every coefficient to zero, so the forecast is just the training mean and the RMSE levels off at a high value. That end forecasts poorly because the model underfits and it throws away useful information in the predictors.
When λ is very small both methods get close to OLS, so The model fits noise in the training data, so it doesnt carry over to 1980–1989 and the RMSE rises, so that end forecasts poorly because the model overfits.

'''


first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

'''How many of the 121 series does the lasso keep? 
Look up the names and transformations of the five series with the largest parameters (in absolute value)
in FRED-MD_updated_appendix.pdf.
This document is available in the Problem Set 5 assignment on Canvas.
Do the signs of the parameters make sense for these predictors of next month’s change in unemployment? Is UNRATE itself among them



Series
USTPU= 	All Employees: Trade, Transportation & Utilities	
NDMANEMP = 	All Employees: Nondurable Goods	
IPMAT= 	IP Materials
HOUSTW	= Housing Starts, West	
CUSR0000SAS	= CPI: Services	

Mostly yes. Faster growth in employment (USTPU, NDMANEMP) and in production (IPMAT) means a stronger economy, so unemployment should fall next month. That fits the negative signs. More housing starts is a forward-looking sign of strength, so a negative sign makes sense there too. I find the positive sign on services inflation harder to explain.
I could image that rising inflation leads to tighter policy and a weaker economy later on. But this coefficient is small and it might just be a correlation that happened to hold in the sample.
Is UNRATE itself selected? No. The lasso doesnt keep this months change in unemployment. The employment growth series carry the same labor market information, and they predict better.

'''


#horse race



origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results




# 2.4a Number of forecasts and % RMSE reduction of each model vs. AR(1)
length(origins)
unrate_results |>
  mutate(pct_RMSE_vs_AR1 = 100 * (RMSE / RMSE[Model == "AR(1)"] - 1))

# Save everything the write-up needs from this slow loop
unrate_race <- tibble(origin_date = fm_u$date[origins],
                      e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso,
                      n_kept = n_kept)
saveRDS(unrate_race, "results/unrate_race.rds")
saveRDS(unrate_results, "results/unrate_results.rds")




dm_ar_lasso <- forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
dm_ar_lasso
saveRDS(dm_ar_lasso, "results/dm_ar_lasso.rds")



unrate_race |>
  ggplot(aes(origin_date, n_kept)) +
  geom_line() +
  labs(title = "Number of Series Kept by the Lasso in Each Training Sample",
       x = "Forecast origin", y = "Series kept (out of 121)") +
  theme_minimal()



penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T  <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR    = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

sparse_dense <- bind_rows(
  penalized_race("UNRATE"),    # should match your results in 2.4
  penalized_race("HOUST")
)
sparse_dense





#part 3

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()


scatterplot_electricity <- ggplot(elec, aes(Temp, Peak)) +
  geom_point(alpha = 0.4) +
  labs(title = "Daily Peak Electricity Demand vs. Daily Maximum Temperature, Victoria",
       x = "Daily maximum temperature (°C)", y = "Peak half-hourly demand (GW)") +
  theme_minimal()
scatterplot_electricity

saveRDS(scatterplot_electricity, "results/scatterplot_electricity.rds")

'
The plot looks this way as the relationship between temperature and electricity demand is not linear. 
At lower temperatures, electricity demand is relatively stable, unless really low to account for heat production in households,
but as temperatures rise, demand increases sharply. This is likely due to increased use of air conditioning during hot weather
whichis more electricity demanding that heat generation.
'

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

'
How many combinations of tuning parameters does the code given above try?
Which combination is chosen? Do deeper trees do better or worse than shallow ones?

It tries 12 combinations of tuning parameters (3 depths x 2 etas x 2 rounds). 
The best combination is depth = 2, eta = 0.3, and rounds = 100 at an RMSE of 0.31.
Shallow trees do better than deep ones. 
'


# ---- 3.3 The horse race (slow) ----------------------------------------------
test_dates  <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end   <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test  <- filter(elec, Date >= start, Date <= end)
  
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw       = test$Lag7,
    linear    = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest    = predict(m_rf, test)$predictions,
    boosting  = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE  = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}

# 3.3a
elec_accuracy(elec_fc)
saveRDS(elec_fc, "results/elec_fc.rds")

# ANSWER 3.3a:
#   Model      RMSE   MAE
'
1 boosting  0.318 0.217
2 quadratic 0.337 0.226
3 forest    0.339 0.226
4 linear    0.489 0.336
5 srw       0.862 0.497
'

# Ranking: boosting, quadratic regression, random forest, linear regression, SRW.
#   All the models that allow a nonlinear temperature effect  are close together and far ahead of the linear regression. The
#   seasonal random walk is by far the worst as the baseline we have. Compared with total daily demand in
#   class, the gap between the linear model and the nonlinear models is pretty large here.


# ---- 3.3b Days in 2014 above the 2012-2013 maximum --------------------------
max_train_peak <- max(elec$Peak[year(elec$Date) <= 2013])
max_train_peak

record_days <- elec_fc |> filter(Actual > max_train_peak)
record_days

# Compare forest/boosting with the quadratic regression on those days
record_days |>
  select(Date, Actual, quadratic, forest, boosting) |>
  mutate(err_quadratic = Actual - quadratic,
         err_forest    = Actual - forest,
         err_boosting  = Actual - boosting)
'
The 2012–2013 max peak is 8.90 GW; 2014 beat it on 5 days, the Jan 14–17 heat wave and Jan 28.
The forest and boosting forecast too low on all of them (7.7–8.8 GW), 
while the temperature squared regression is close or too high. Trees forecast averages of past data,
so they cant go above the highest peak in training. The regression keeps rising with temperature. 
It would matter as underforecasting the biggest peaks would cause blackouts.
'

