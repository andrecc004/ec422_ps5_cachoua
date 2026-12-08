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

'
2.1b. Compute the mean of the target variable (next month’s change in the unemployment rate) 
over the training sample and over the validation sample. (Hint: use y_train, y_val, and the function mean().) 
Are the means close to zero? What do these means tell you about the level of the unemployment rate over each sample?

The mean for both are close to zero with y_train at 0.002531646 and y_val at -0.005.
This indicates that the unemployment rate was relatively stable over both the training and val periods, 
with only small changes on average from month to month. The slight positive mean in the training sample means theres
a small upward trend in unemployment during that time, while the slight negative mean in the validation sample contrarily shows
a small downward trend in unemployment during that period. 
'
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

'
Which value of  is chosen for each method? Using the plot produced by the code above,
explain what happens to the validation RMSE when  is very large and when it is very small.
Why does each end of the plot forecast poorly?

The validation sample picks λ ≈ 0.0126 for the lasso and λ ≈ 0.287 for ridge.
When λ is very large, the penalty pushes every coefficient to zero, so the forecast is just the training mean and the RMSE levels off at a high value. That end forecasts poorly because the model underfits and it throws away useful information in the predictors.
When λ is very small both methods get close to OLS, so The model fits noise in the training data, so it doesnt carry over to 1980–1989 and the RMSE rises, so that end forecasts poorly because the model overfits.

'


first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

'How many of the 121 series does the lasso keep? 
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

'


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





##################################part 3Peak Electricity Demand
##################################part 3 Peak Electricity Demand
##################################part 3Peak Electricity Demand
##################################part 3Peak Electricity Demand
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


#3.3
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


#3.4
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

features2 <- c(features, "TempLag1")   # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end   <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test  <- filter(elec, Date >= start, Date <= end)
  
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2  <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                     max_depth = best$depth, learning_rate = best$eta,
                     nthreads = 1, seed = 422)
  
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag  = predict(m_xgb2, test[features2])))
}

elec_accuracy(elec_fc2)
saveRDS(elec_fc2, "results/elec_fc2.rds")

# Side-by-side: original models plus the TempLag1 versions
elec_fc |>
  left_join(select(elec_fc2, -Actual), by = "Date") |>
  elec_accuracy()


# ANSWER 3.4:
# Quadratic regression: RMSE falls from 0.337 to 0.272 (about 19% better).
# Boosting: RMSE falls from 0.318 to 0.300 (about 6% better).
# The quadratic regression with yesterday's temperature is now the best model overall.
#   One sensible new feature helped more than switching to a better model, so this means good
#   features matter more than how complex is the model we choose.




##################### part 4Forecasting Recessions
##################### part 4Forecasting Recessions
##################### part 4Forecasting Recessions
##################### part 4Forecasting Recessions

library(fredr)


ids <- c("USREC", "GS10", "TB3MS", "UNRATE")

rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")

write_csv(rec_raw, "data/recession_data.csv")
rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)


rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term   = GS10 - TB3MS,                 # term spread
           dunemp = UNRATE - lag(UNRATE, 3),      # 3-month change in unemployment
           rec_h  = lead(USREC, h)) |>            # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                       # outcomes known by month o
    m_term  <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both  <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf    <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                      probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y      = d$rec_h[o],
      bench       = mean(train$rec_h),
      logit_term  = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both  = predict(m_both, d[o, ], type = "response"),
      forest      = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)

saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# ---- 4.3 Brier scores and AUC -----------------------------------------------
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC   = as.numeric(auc(y, p, quiet = TRUE)))
}

# 4.3a
score(rec_fc_3)  |> arrange(Brier)
score(rec_fc_12) |> arrange(Brier)

#  Model        Brier   AUC
'
  1 logit_term  0.0843 0.815
2 logit_both  0.0861 0.790
3 bench       0.0924 0.565
4 forest      0.0937 0.757
5 logit_unemp 0.0938 0.600

The unemployment change is best at h = 3 and the term spread is best at h = 12. 
Neither one beats the benchmark at both horizons. 
The term spread looks ahead so the yield curve inverts well before a recession.
Also rising unemployment is a coincident signal that only shows up once a recession begins.
'

# 4.3b Count recessions (distinct episodes) in the full sample and test sample
rec_episodes <- function(df) sum(diff(c(0, df$USREC)) == 1)
rec_raw |> filter(date >= as.Date("1954-01-01")) |> rec_episodes()   # full sample
rec_raw |> filter(date >= as.Date("1979-12-01")) |> rec_episodes()   # test period

# ANSWER 4.3b:
# The random forest never wins. At h = 3 it beats the benchmark Brier 0.092 vs.
#   0.097 but loses to the unemployment logit 0.082 and the logit with both
#   predictors 0.085. At h = 12 its Brier 0.094 is worse than the benchmark.
# I think the problem is too few recessions, only 11 in the full sample since 1954 and 6 in
#   the test period. And a flexible model needs many examples to learn a complicated
#   shape, so it overfits these few episodes. The logit's simple, smooth relationship
#   generalizes better.

# ---- 4.4a h = 3 forecasts from the unemployment-change logit ----------------
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# ANSWER 4.4a:
# The forecast mostly rises once a recession is already under way, or right at its
#   start, rather than giving much advance warning; it spikes in 1980-82, 1990-91,
#   2001, 2008-09 and 2020 as unemployment jumps. For a
#   policymaker who wants to prevent recessions this is of limited use: by the time
#   the signal fires, the downturn has begun, and policy acts with long lags. It is
#   more useful for confirming a recession quickly and for reacting faster than for preventing one.



# 4.4 b
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# ANSWER 4.4b: 
'
 bin       months avg_forecast share_recession
  <fct>      <int>        <dbl>           <dbl>
1 (0,0.1]      255       0.0692         0.00392
2 (0.1,0.2]    212       0.134          0.118  
3 (0.2,0.4]     47       0.278          0.447  
4 (0.4,1]       24       0.609          0.417  
'

# The ROC curve sits well above the 45 degree line, so the forecasts rank
#   recession months well. Calibration is only rough:
#   (0, 0.1]:   avg forecast 0.069 vs. actual 0.004  -> too high
#   (0.1, 0.2]: avg forecast 0.134 vs. actual 0.118  -> about right (slightly high)
#   (0.2, 0.4]: avg forecast 0.278 vs. actual 0.447  -> too low
#   (0.4, 1]:   avg forecast 0.609 vs. actual 0.417  -> too high
# The forecasts are too high in the lowest and highest groups and too low in the
#   0.2-0.4 group.




# 4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

#  4.4c
# TPR = 0.491 itflags about 49% of recession months, so the manufacturer
#   cuts back ahead of about half of recession months and misses the other half.
# FPR = 0.058: it now false signals in about 6% of non recession months, so
#   false alarms are rare.
# If a missed recession is much more costly than a false alarm, the manufacturer
#   should LOWER the threshold. That catches more recessions (higher TPR) at the
#   cost of more false alarms (higher FPR).


#reflection
'
WIth machine learning won the unemployment race the lasso beat the AR(1) and ridge.
In the electricity race, boosting won at first, but once I added yesterdays
temperature the simple quadratic regression came out on top, and the trees couldnt 
forecast the record heat wave peaks.
For recessions, simple logits beat the random forest because there were too few recessions to learn from. 
My takeaway is that ML is worth it when there are lots of predictors and lots of data, and the future looks like the past,
otherwise, a simple model with good features usually does just as well.

'


