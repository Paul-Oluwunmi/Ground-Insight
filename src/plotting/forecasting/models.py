"""
Public forecasting API facade.

Keeps existing imports (`from .models import run_forecast_evaluation`) stable
while implementation lives in focused modules.
"""

from .ar_model import forecast_ar_ridge
from .baselines import forecast_persistence, forecast_seasonal_naive
from .boosting import forecast_gradient_boosting, forecast_gradient_boosting_direct
from .data_prep import prepare_daily_series, time_holdout_split
from .evaluation import (
    compare_all_models,
    rolling_origin_backtest,
    run_forecast_evaluation,
)
from .intervals import lead_time_intervals as residual_intervals
from .random_forest_model import forecast_random_forest, make_lag_features
from .registry import MODEL_FUNCS
from .sarimax_model import forecast_sarimax

__all__ = [
    "MODEL_FUNCS",
    "prepare_daily_series",
    "time_holdout_split",
    "forecast_persistence",
    "forecast_seasonal_naive",
    "forecast_ar_ridge",
    "forecast_sarimax",
    "forecast_random_forest",
    "forecast_gradient_boosting",
    "forecast_gradient_boosting_direct",
    "make_lag_features",
    "residual_intervals",
    "run_forecast_evaluation",
    "rolling_origin_backtest",
    "compare_all_models",
]
