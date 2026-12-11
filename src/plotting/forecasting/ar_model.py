"""
AR(1) groundwater forecast with optional lag-1 rainfall term.

Uses moment estimators only (no LAPACK / sklearn linear solvers) for
environment robustness on Windows builds where dense solvers crash.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    MIN_AR_POINTS,
    RAINFALL_FILL_DAYS,
)


def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Covariance/variance slope without calling LAPACK/lstsq."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sum(x * x))
    if denom <= 0:
        return 0.0
    return float(np.sum(x * y) / denom)


def forecast_ar_ridge(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool = True,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.Series:
    """
    One-step AR(1) iterated `horizon` times.

    Model: level_t = c + phi * level_{t-1} [+ beta * rain_{t-1}]

    Rainfall handling (explicit):
    - If `use_rainfall` and rainfall exists, beta is fit on lag-1 rain vs AR residual.
    - Future rain is unknown, so each forecast step uses a constant fill equal to
      the mean rainfall over the last RAINFALL_FILL_DAYS of the training window.
      This is not a rainfall forecast.
    """
    level = train["level"].astype(float).values
    if len(level) < MIN_AR_POINTS:
        raise ValueError(
            f"Not enough rows for AR forecast "
            f"(need ≥ {MIN_AR_POINTS}, got {len(level)})"
        )

    y1 = level[1:]
    y0 = level[:-1]
    phi = float(np.clip(_safe_slope(y0, y1), -0.99, 0.99))
    c = float(y1.mean() - phi * y0.mean())

    beta = 0.0
    rain_fill = 0.0
    if use_rainfall and rainfall_column in train.columns:
        rain = train[rainfall_column].fillna(0.0).astype(float).values
        if len(rain) == len(level) and np.nanstd(rain) > 0:
            resid = y1 - (c + phi * y0)
            beta = _safe_slope(rain[:-1], resid)
            rain_fill = float(np.nanmean(rain[-RAINFALL_FILL_DAYS:]))

    history_level = float(level[-1])
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    preds = [float(c + phi * history_level + beta * rain_fill)]
    history_level = preds[0]
    for _ in range(1, horizon):
        yhat = float(c + phi * history_level + beta * rain_fill)
        preds.append(yhat)
        history_level = yhat

    return pd.Series(preds, index=idx, name="ar_ridge")
