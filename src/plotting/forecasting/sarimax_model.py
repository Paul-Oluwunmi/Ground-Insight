"""
Forecasts from the ``statsmodels`` SARIMAX model (Seabold & Perktold 2010).

Two models in the app share this code (only the model orders differ):

- AR(1):    ``order=(1, 0, 0)`` with a constant (see ``ar_model``)
- SARIMAX:  ``order=(1, 1, 0)`` with a seasonal AR term at lag ``seasonal_period``

Rainfall, when used, is an outside ("exogenous") input, so the model is a
regression of the level on same-day rainfall with ARIMA errors (Hyndman &
Athanasopoulos, *Forecasting: Principles and Practice*, ch. 10). Fitting,
missing values and the coefficient limits that keep the model stable are all
handled by statsmodels; nothing here is hand-written.

Missing data: statsmodels' state-space models accept missing levels directly, so
gaps in the record are not filled or shifted. A day without rainfall cannot say
anything about the rainfall coefficient, so the level on that day is left out of
the fit (the rainfall value there is a placeholder that does not enter the fit).

Future rain is unknown. The fitted model is run once for each past year's
rainfall on the same calendar dates (``rain_traces``, as in NOAA ensemble
streamflow prediction) and the forecasts are averaged. This is not a rainfall
forecast.
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .constants import MIN_AR_POINTS, MIN_SARIMAX_POINTS
from .data_prep import calendar_grid, rain_traces, recent_rain_fill
from .settings import ForecastSettings, resolve


def fit_and_forecast(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool,
    settings: Optional[ForecastSettings],
    *,
    name: str,
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 0),
    trend: Optional[str] = None,
    min_points: int = MIN_AR_POINTS,
) -> pd.Series:
    """Fit a statsmodels SARIMAX on the training series and forecast ``horizon`` days."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    s = resolve(settings)
    grid = calendar_grid(train, s.rainfall_column, use_rainfall)
    level = pd.Series(grid.level, index=grid.index)

    rain_fill = recent_rain_fill(grid.rain, s.rain_recent_days)
    traces = rain_traces(grid, horizon)
    use_rain = grid.rain is not None and rain_fill is not None and traces is not None
    note = ""
    if use_rainfall and grid.rain is not None and rain_fill is None:
        note = f"Rainfall dropped: no rainfall observed in the last {s.rain_recent_days} days."
    elif use_rainfall and grid.rain is not None and traces is None:
        note = "Rainfall dropped: no earlier year has complete rainfall for the forecast dates."

    exog = None
    if use_rain:
        known = np.isfinite(grid.rain)
        usable = int((np.isfinite(grid.level) & known).sum())
        if usable >= min_points and np.nanstd(grid.rain[known]) > 0:
            level = level.where(known)
            exog = pd.DataFrame(
                {"rain": np.where(known, grid.rain, 0.0)}, index=grid.index
            )
        else:
            use_rain = False
            note = "Rainfall dropped: too few days with rainfall observed."

    n_obs = int(level.notna().sum())
    if n_obs < min_points:
        raise ValueError(
            f"Not enough observed days for this model (need ≥ {min_points}, got {n_obs})"
        )

    model = SARIMAX(
        level,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = model.fit(disp=False)
    converged = bool(fitted.mle_retvals.get("converged", True))

    if use_rain:
        runs = np.vstack(
            [
                np.asarray(
                    fitted.forecast(
                        steps=horizon, exog=path[1 : horizon + 1].reshape(-1, 1)
                    ),
                    dtype=float,
                )
                for path in traces
            ]
        )
        preds = runs.mean(axis=0)
    else:
        preds = np.asarray(fitted.forecast(steps=horizon), dtype=float)

    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    out = pd.Series(preds, index=idx, name=name)
    out.attrs["statsmodels"] = {
        "engine": "statsmodels SARIMAX",
        "order": order,
        "seasonal_order": seasonal_order,
        "params": {k: float(v) for k, v in fitted.params.items()},
        "aic": float(fitted.aic),
        "n_obs": n_obs,
        "converged": converged,
        "rain_used": bool(use_rain),
        "n_rain_traces": int(len(traces)) if use_rain else 0,
        "note": note,
    }
    return out


def forecast_sarimax(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> pd.Series:
    """Seasonal ARIMA (1,1,0) x (1,0,0,s) with optional rainfall (series ``sarimax``)."""
    s = resolve(settings)
    period = int(s.seasonal_period)
    if period < 2:
        raise ValueError("Seasonal period must be 2 or more.")
    return fit_and_forecast(
        train,
        horizon,
        use_rainfall,
        s,
        name="sarimax",
        order=(1, 1, 0),
        seasonal_order=(1, 0, 0, period),
        trend=None,
        min_points=MIN_SARIMAX_POINTS,
    )
