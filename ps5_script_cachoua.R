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














