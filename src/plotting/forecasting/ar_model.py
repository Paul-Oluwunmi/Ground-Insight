"""
AR(1) groundwater forecast with optional rainfall, via ``statsmodels`` SARIMAX.

    level_t = c + beta * rain_t + u_t,   u_t = phi * u_(t-1) + e_t

(regression with AR(1) errors). Estimation, stability limits and missing days are
handled by statsmodels; see ``sarimax_model`` for the details shared with the
seasonal model.
"""

from __future__ import annotations

import pandas as pd

from .constants import MIN_AR_POINTS
from .sarimax_model import fit_and_forecast
from .settings import ForecastSettings


def forecast_ar1(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> pd.Series:
    """AR(1) with a constant and optional rainfall input (series ``ar1``)."""
    return fit_and_forecast(
        train,
        horizon,
        use_rainfall,
        settings,
        name="ar1",
        order=(1, 0, 0),
        trend="c",
        min_points=MIN_AR_POINTS,
    )
