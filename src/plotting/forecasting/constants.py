"""
Explicit forecasting constants.

All thresholds and defaults used by forecasting live here so behaviour is
easy to find and change without hunting through model code.
"""

# Minimum usable daily groundwater points before any forecast is attempted.
MIN_DAILY_POINTS = 60

# Extra history required beyond the hold-out horizon (train must stay usable).
MIN_TRAIN_AFTER_HOLDOUT = 30

# AR(1) needs enough consecutive daily levels to estimate phi/c stably.
MIN_AR_POINTS = 40

# Random Forest needs enough rows after lag construction.
MIN_RF_FEATURE_ROWS = 50

# Lag and rolling windows used for Random Forest / GBM features.
RF_LAGS = (1, 2, 3, 7, 14, 30)
RF_ROLL_WINDOWS = (7, 30)
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 12
RF_RANDOM_STATE = 42

# Seasonal ARX (SARIMAX-style, LAPACK-free).
MIN_SARIMAX_POINTS = 60
SARIMAX_SEASONAL_PERIOD = 7  # weekly seasonality on daily series

# Pure-NumPy gradient boosting (kept modest for interactive Dash use).
MIN_GBM_FEATURE_ROWS = 50
GBM_N_ESTIMATORS = 40
GBM_MAX_DEPTH = 2
GBM_LEARNING_RATE = 0.1
GBM_MIN_LEAF = 10
GBM_N_THRESHOLDS = 8

# Seasonal-naive uses a fixed annual lag (calendar days).
SEASONAL_NAIVE_LAG_DAYS = 365
# If the exact seasonal lag day is missing, average this ± window (days).
SEASONAL_NAIVE_SEARCH_DAYS = 3

# When rainfall is used in multi-step forecasts, future rain is unknown.
# We fill each future step with the mean of the last N training days of rainfall.
# This is a constant fill, not a rainfall forecast.
RAINFALL_FILL_DAYS = 30
DEFAULT_RAINFALL_COLUMN = "mm_Rain"

# Hold-out residual quantiles used for the forward prediction band.
# 0.1 / 0.9 ⇒ an 80% residual interval under an i.i.d. residual assumption.
INTERVAL_LOWER_Q = 0.1
INTERVAL_UPPER_Q = 0.9
INTERVAL_MIN_RESIDUALS = 5

# Rolling-origin defaults (UI may override horizon/step).
ROLLING_DEFAULT_ORIGINS = 5
ROLLING_MIN_HISTORY_BEFORE_ORIGIN = 60

# How many recent observed days to draw behind the forecast on the plot.
HISTORY_PLOT_DAYS = 400

# Probabilistic verification (CRPS / Brier / reliability).
# Low-level "drought" event = level below this quantile of the training series.
DROUGHT_EVENT_QUANTILE = 0.20
# Minimum residual-ensemble members before ensemble CRPS/Brier is attempted.
VERIFICATION_MIN_ENSEMBLE = 2
# Probability bins for reliability diagrams.
RELIABILITY_N_BINS = 10

# Registered model ids used by the UI dropdown and evaluation entry points.
MODEL_IDS = (
    "persistence",
    "seasonal_naive",
    "ar_ridge",  # historical id; implementation is AR(1) + optional rainfall
    "sarimax",  # seasonal ARX (SARIMAX-style)
    "random_forest",
    "gradient_boosting",  # recursive multistep GBM
    "gradient_boosting_direct",  # direct multistep GBM (one model per lead)
)
