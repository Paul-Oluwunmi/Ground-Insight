"""
Model registry: maps stable UI/model ids to forecast callables.
"""

from __future__ import annotations

from typing import Callable, Dict

from .ar_model import forecast_ar_ridge
from .baselines import forecast_persistence, forecast_seasonal_naive
from .boosting import forecast_gradient_boosting, forecast_gradient_boosting_direct
from .random_forest_model import forecast_random_forest
from .sarimax_model import forecast_sarimax

# Each callable signature: (train, horizon, **kwargs) -> pd.Series
MODEL_FUNCS: Dict[str, Callable] = {
    "persistence": lambda train, horizon, **kw: forecast_persistence(train, horizon),
    "seasonal_naive": lambda train, horizon, **kw: forecast_seasonal_naive(
        train, horizon
    ),
    # Historical id "ar_ridge"; implementation is AR(1) + optional rainfall.
    "ar_ridge": lambda train, horizon, **kw: forecast_ar_ridge(
        train, horizon, use_rainfall=kw.get("use_rainfall", True)
    ),
    "sarimax": lambda train, horizon, **kw: forecast_sarimax(
        train, horizon, use_rainfall=kw.get("use_rainfall", True)
    ),
    "random_forest": lambda train, horizon, **kw: forecast_random_forest(
        train, horizon
    ),
    "gradient_boosting": lambda train, horizon, **kw: forecast_gradient_boosting(
        train, horizon
    ),
    "gradient_boosting_direct": lambda train, horizon, **kw: forecast_gradient_boosting_direct(
        train, horizon
    ),
}
