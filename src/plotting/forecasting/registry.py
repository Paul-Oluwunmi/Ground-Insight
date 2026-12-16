"""
Model registry: maps stable UI/model ids to forecast callables.
"""

from __future__ import annotations

from typing import Callable, Dict

from .ar_model import forecast_ar1
from .baselines import forecast_persistence, forecast_seasonal_naive
from .random_forest_model import forecast_random_forest
from .sarimax_model import forecast_sarimax

# Each callable signature: (train, horizon, **kwargs) -> pd.Series
MODEL_FUNCS: Dict[str, Callable] = {
    "persistence": lambda train, horizon, **kw: forecast_persistence(train, horizon),
    "seasonal_naive": lambda train, horizon, **kw: forecast_seasonal_naive(
        train, horizon, settings=kw.get("settings")
    ),
    # AR(1) + optional rainfall.
    "ar1": lambda train, horizon, **kw: forecast_ar1(
        train,
        horizon,
        use_rainfall=kw.get("use_rainfall", True),
        settings=kw.get("settings"),
    ),
    "sarimax": lambda train, horizon, **kw: forecast_sarimax(
        train,
        horizon,
        use_rainfall=kw.get("use_rainfall", True),
        settings=kw.get("settings"),
    ),
    "random_forest": lambda train, horizon, **kw: forecast_random_forest(
        train,
        horizon,
        use_rainfall=kw.get("use_rainfall", True),
        settings=kw.get("settings"),
    ),
}
