"""
Simple forecasting baselines: persistence and seasonal-naive.
"""

from __future__ import annotations

import pandas as pd

from .constants import SEASONAL_NAIVE_LAG_DAYS, SEASONAL_NAIVE_SEARCH_DAYS


def forecast_persistence(train: pd.DataFrame, horizon: int) -> pd.Series:
    """Last observed groundwater level continues unchanged for `horizon` days."""
    last = float(train["level"].iloc[-1])
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    return pd.Series(last, index=idx, name="persistence")


def forecast_seasonal_naive(
    train: pd.DataFrame,
    horizon: int,
    season_length: int = SEASONAL_NAIVE_LAG_DAYS,
) -> pd.Series:
    """
    For each forecast day, use the level from `season_length` days earlier.

    If that exact day is missing:
    1. use the mean of levels within ±SEASONAL_NAIVE_SEARCH_DAYS of that lag day;
    2. if that window is also empty, use the last observed training level.
    """
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    preds = []
    search = pd.Timedelta(days=SEASONAL_NAIVE_SEARCH_DAYS)
    last_level = float(train["level"].iloc[-1])
    for ts in idx:
        hist = ts - pd.Timedelta(days=season_length)
        if hist in train.index:
            preds.append(float(train.loc[hist, "level"]))
            continue
        window = train.loc[
            (train.index >= hist - search) & (train.index <= hist + search),
            "level",
        ]
        preds.append(float(window.mean()) if len(window) else last_level)
    return pd.Series(preds, index=idx, name="seasonal_naive")
