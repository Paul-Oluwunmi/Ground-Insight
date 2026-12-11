"""
Seasonal ARX forecast (SARIMAX-style) without LAPACK.

Full statsmodels SARIMAX is not used here: some Windows environments crash
inside dense solvers. This module fits a transparent seasonal ARX by moments:

    level_t = c + φ level_{t-1} + Φ level_{t-s} + β rain_{t-1}

with seasonal period ``s`` (default 7 days). Future rainfall uses the same
constant fill convention as the AR(1) model (not a rainfall forecast).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    MIN_SARIMAX_POINTS,
    RAINFALL_FILL_DAYS,
    SARIMAX_SEASONAL_PERIOD,
)


def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sum(x * x))
    if denom <= 0:
        return 0.0
    return float(np.sum(x * y) / denom)


def forecast_sarimax(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool = True,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
    seasonal_period: int = SARIMAX_SEASONAL_PERIOD,
) -> pd.Series:
    """
    Iterate a fitted seasonal ARX model for ``horizon`` daily steps.

    Returns a Series named ``sarimax``.
    """
    s = int(seasonal_period)
    if s < 2:
        raise ValueError("seasonal_period must be ≥ 2")

    level = train["level"].astype(float).values
    if len(level) < max(MIN_SARIMAX_POINTS, s + 10):
        raise ValueError(
            f"Not enough rows for seasonal ARX "
            f"(need ≥ {max(MIN_SARIMAX_POINTS, s + 10)}, got {len(level)})"
        )

    # Design for times t = s .. n-1 using y_{t-1} and y_{t-s}
    y = level[s:]
    lag1 = level[s - 1 : -1]
    lags = level[:-s]
    n = min(len(y), len(lag1), len(lags))
    y, lag1, lags = y[:n], lag1[:n], lags[:n]

    # Fit φ on lag-1 after removing seasonal mean effect approximately:
    # first fit seasonal coefficient on lag-s, then φ on residual.
    Phi = float(np.clip(_safe_slope(lags, y), -0.99, 0.99))
    seasonal_part = Phi * lags
    resid_s = y - seasonal_part
    phi = float(np.clip(_safe_slope(lag1, resid_s), -0.99, 0.99))
    c = float(resid_s.mean() - phi * lag1.mean())

    beta = 0.0
    rain_fill = 0.0
    if use_rainfall and rainfall_column in train.columns:
        rain = train[rainfall_column].fillna(0.0).astype(float).values
        rain_lag = rain[s - 1 : s - 1 + n]
        if len(rain_lag) == n and float(np.nanstd(rain_lag)) > 0:
            fitted = c + phi * lag1 + seasonal_part
            resid = y - fitted
            beta = _safe_slope(rain_lag, resid)
            rain_fill = float(np.nanmean(rain[-RAINFALL_FILL_DAYS:]))

    history = list(level.astype(float))
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    preds = []
    for _ in range(horizon):
        yhat = float(
            c
            + phi * history[-1]
            + Phi * history[-s]
            + beta * rain_fill
        )
        preds.append(yhat)
        history.append(yhat)

    out = pd.Series(preds, index=idx, name="sarimax")
    out.attrs["sarimax_style"] = {
        "form": "c + phi*y(t-1) + Phi*y(t-s) + beta*rain(t-1)",
        "seasonal_period": s,
        "phi": phi,
        "Phi": Phi,
        "c": c,
        "beta": beta,
        "engine": "seasonal_arx_moments",
        "note": (
            "LAPACK-free seasonal ARX used instead of statsmodels SARIMAX "
            "for environment robustness."
        ),
    }
    return out
