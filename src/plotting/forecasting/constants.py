"""
Explicit forecasting constants.

All thresholds and defaults used by forecasting live here so behaviour is
easy to find and change without hunting through model code.

Anything that is a judgement call is a DEFAULT for a user-adjustable setting
(see ``settings.py``; the dashboard shows them under "Advanced settings").
Items marked "fixed" are facts of nature or minimum sample sizes needed for a
calculation to be numerically meaningful.
"""

# Fixed: average length of a year in days (used for the time-of-year features).
DAYS_PER_YEAR = 365.25

# Minimum usable daily groundwater points before any forecast is attempted.
MIN_DAILY_POINTS = 60

# Extra history required beyond the hold-out horizon (train must stay usable).
MIN_TRAIN_AFTER_HOLDOUT = 30

# AR(1) needs enough consecutive daily levels to estimate phi/c stably.
MIN_AR_POINTS = 40

# Random Forest needs enough rows after lag construction.
MIN_RF_FEATURE_ROWS = 50

# Lag and rolling windows used for the Random Forest features.
RF_LAGS = (1, 2, 3, 7, 14, 30)
RF_ROLL_WINDOWS = (7, 30)
RF_RANDOM_STATE = 42

# SARIMAX (statsmodels) model: minimum observed days, and the seasonal period default.
MIN_SARIMAX_POINTS = 60
SARIMAX_SEASONAL_PERIOD = 7  # weekly seasonality on daily series

# Level gaps up to this many days are linearly bridged when building tree-model
# features (training targets always use observed values only).
MAX_INTERP_GAP_DAYS = 14


# Seasonal-naive uses a fixed annual lag (calendar days).
SEASONAL_NAIVE_LAG_DAYS = 365
# If the exact seasonal lag day is missing, average this ± window (days).
SEASONAL_NAIVE_SEARCH_DAYS = 3

# Words that suggest a column holds rainfall (used only to pre-select a column).
RAINFALL_NAME_HINTS = ("rain", "precip")

# Recent days of rainfall used to decide whether rainfall is still being recorded
# and to fill unobserved recent days when building model inputs (default; setting).
RAINFALL_FILL_DAYS = 30
# Rainfall totals/averages (days) used as tree-model inputs (default; setting).
RAIN_FEATURE_WINDOWS = (7, 30)
# A rainfall window needs at least this share of its days observed (fixed).
RAIN_FEATURE_MIN_SHARE = 0.7

# Future rain is unknown. Each past year's rainfall on the same calendar dates is
# used as one possible future ("ensemble streamflow prediction" style, as used by
# the US National Weather Service), and the forecasts are averaged. (No setting.)

# Rainfall column pre-selected when it exists.
DEFAULT_RAINFALL_COLUMN = "mm_Rain"

# Hold-out residual quantiles used for the forward prediction band.
# 0.1 / 0.9 ⇒ an 80% residual interval under an i.i.d. residual assumption.
INTERVAL_LOWER_Q = 0.1
INTERVAL_UPPER_Q = 0.9
INTERVAL_MIN_RESIDUALS = 5

# Earlier tests ("rolling origins") used for bands and scores (default; setting).
DEFAULT_N_ORIGINS = 8
# When the days between tests is left automatic: half the horizon, but at least this.
MIN_AUTO_ORIGIN_STEP = 7
# Fixed: history needed before the first earlier test for a model to be fitted.
ROLLING_MIN_HISTORY_BEFORE_ORIGIN = 60

# How many recent observed days to draw behind the forecast on the plot (default).
HISTORY_PLOT_DAYS = 400

# Level-shift check: Pettitt (1979) change-point test on monthly means, flagged when
# its p-value is at or below this (the usual 5% convention; a setting).
PETTITT_ALPHA = 0.05

# The lead-time skill table shows at most about this many forecast days.
LEAD_TABLE_MAX_ROWS = 15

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
    "ar1",  # AR(1) + optional rainfall (statsmodels)
    "sarimax",  # seasonal ARIMA + optional rainfall (statsmodels)
    "random_forest",
)

# Friendly names shown to users (ids above are internal).
MODEL_LABELS = {
    "persistence": "Persistence",
    "seasonal_naive": "Seasonal-naive",
    "ar1": "AR(1)",
    "sarimax": "SARIMAX",
    "random_forest": "Random Forest",
    "compare": "Compare all models",
}


def model_label(text: str) -> str:
    """Replace a leading internal model id with its friendly name.

    Works for plain ids ("ar1") and ids followed by a note
    ("ar1 (latest hold-out)").
    """
    text = str(text)
    for key in sorted(MODEL_LABELS, key=len, reverse=True):
        if text == key or text.startswith(key + " "):
            return MODEL_LABELS[key] + text[len(key):]
    return text
