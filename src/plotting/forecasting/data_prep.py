"""
Daily series construction and time-ordered hold-out splits for forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.data_loading.utils import polars_to_pandas

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    MIN_DAILY_POINTS,
    MIN_TRAIN_AFTER_HOLDOUT,
)


def to_pandas_frame(data) -> pd.DataFrame:
    """Accept pandas or polars; return DateTime-sorted pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = polars_to_pandas(data)
    if "DateTime" not in df.columns:
        raise ValueError("Data must contain a DateTime column")
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    return df.dropna(subset=["DateTime"]).sort_values("DateTime")


def slice_date_range(data, start=None, end=None) -> pd.DataFrame:
    """
    Keep only the rows from ``start`` to ``end`` (both whole days, inclusive).

    Either end may be empty (no limit). Everything downstream (fitting, earlier
    tests, scores, checks) then works on just this range.
    """
    df = to_pandas_frame(data)
    start_ts = pd.Timestamp(start) if start not in (None, "") else None
    end_ts = pd.Timestamp(end) if end not in (None, "") else None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError("The start date must be on or before the end date.")
    if start_ts is not None:
        df = df[df["DateTime"] >= start_ts.normalize()]
    if end_ts is not None:
        df = df[df["DateTime"] < end_ts.normalize() + pd.Timedelta(days=1)]
    if df.empty:
        raise ValueError("There is no data in the chosen date range.")
    return df


def prepare_daily_series(
    data,
    well: str,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.DataFrame:
    """
    Build a daily groundwater series (and optional rainfall) for forecasting.

    Groundwater levels are daily means. Rainfall is daily sum (mm), when present.
    Rows without a groundwater level are dropped.
    """
    df = to_pandas_frame(data)
    if well not in df.columns:
        raise ValueError(f"Well '{well}' not found")

    cols = ["DateTime", well]
    has_rain = rainfall_column in df.columns
    if has_rain:
        cols.append(rainfall_column)

    daily = (
        df[cols]
        .set_index("DateTime")
        .apply(pd.to_numeric, errors="coerce")
        .resample("D")
        .mean()
    )
    daily = daily.rename(columns={well: "level"})
    if has_rain:
        daily[rainfall_column] = (
            df[["DateTime", rainfall_column]]
            .set_index("DateTime")[rainfall_column]
            .apply(pd.to_numeric, errors="coerce")
            .resample("D")
            .sum(min_count=1)
        )
    daily = daily.dropna(subset=["level"])
    if len(daily) < MIN_DAILY_POINTS:
        raise ValueError(
            f"Need at least {MIN_DAILY_POINTS} daily points for forecasting; "
            f"got {len(daily)}"
        )
    return daily


def time_holdout_split(
    series: pd.DataFrame,
    horizon: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split by calendar days (strictly time-ordered).

    The forecast origin is the last observed day on or before
    ``last_day - horizon``. The test set holds the observed rows inside the next
    ``horizon`` calendar days, so lead k always means "k days after the origin"
    even when some days are missing.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    cutoff = series.index[-1] - pd.Timedelta(days=horizon)
    train = series.loc[series.index <= cutoff]
    if len(train) < MIN_TRAIN_AFTER_HOLDOUT:
        raise ValueError(
            f"Series too short for horizon={horizon} "
            f"(only {len(train)} observed days before the hold-out; "
            f"need ≥ {MIN_TRAIN_AFTER_HOLDOUT})"
        )
    origin = train.index[-1]
    test = series.loc[
        (series.index > origin) & (series.index <= origin + pd.Timedelta(days=horizon))
    ]
    if len(test) == 0:
        raise ValueError(
            f"No observed levels in the {horizon} days after the forecast origin"
        )
    return train, test


def lead_observed(train: pd.DataFrame, test: pd.DataFrame, horizon: int) -> np.ndarray:
    """Observed level for leads 1..horizon after the train end (NaN = no observation)."""
    idx = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return test["level"].astype(float).reindex(idx).to_numpy()


def lead_forecast(train: pd.DataFrame, pred: pd.Series, horizon: int) -> np.ndarray:
    """Forecast for leads 1..horizon after the train end, as a plain array."""
    idx = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pred.astype(float).reindex(idx).to_numpy()


@dataclass
class CalendarGrid:
    """Level (and optional rainfall) on a complete daily calendar; NaN = missing."""

    index: pd.DatetimeIndex
    level: np.ndarray
    rain: Optional[np.ndarray]


def calendar_grid(
    train: pd.DataFrame,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
    use_rainfall: bool = True,
) -> CalendarGrid:
    """
    Put the training frame on a gap-free daily calendar so "lag k" always means
    k calendar days. Missing days stay NaN (rainfall is never filled with zero).
    """
    idx = pd.date_range(train.index[0], train.index[-1], freq="D")
    level = train["level"].astype(float).reindex(idx).to_numpy()
    rain = None
    if use_rainfall and rainfall_column in train.columns:
        r = train[rainfall_column].astype(float).reindex(idx).to_numpy()
        if np.isfinite(r).any():
            rain = r
    return CalendarGrid(index=idx, level=level, rain=rain)


def rain_traces(grid: CalendarGrid, horizon: int) -> Optional[np.ndarray]:
    """
    Possible futures for rainfall, one per past year (ensemble streamflow
    prediction style, as used by the US National Weather Service).

    Trace ``j`` is the rainfall measured on the same calendar dates ``j`` years
    earlier. Returns an array of shape (n_traces, horizon + 1): column ``k`` is the
    rainfall for the day ``origin + k`` (column 0 is the origin day, which uses the
    observed rainfall when it exists). Only years with complete rainfall for every
    needed date are kept; returns None when there are none.
    """
    rain = grid.rain
    if rain is None or horizon < 0:
        return None
    index = grid.index
    dates = pd.date_range(index[-1], periods=horizon + 1, freq="D")
    n_years = int((index[-1] - index[0]).days / 365.25) + 1
    traces = []
    for years in range(1, n_years + 1):
        pos = index.get_indexer(dates - pd.DateOffset(years=years))
        if (pos < 0).any():
            continue
        values = rain[pos].astype(float)
        if np.isfinite(rain[-1]):
            values[0] = float(rain[-1])
        if np.isfinite(values).all():
            traces.append(values)
    if not traces:
        return None
    return np.vstack(traces)


def recent_rain_fill(rain: Optional[np.ndarray], days: int) -> Optional[float]:
    """Mean of the observed rainfall in the last ``days`` calendar days (None if none)."""
    if rain is None:
        return None
    tail = rain[-days:]
    tail = tail[np.isfinite(tail)]
    return float(tail.mean()) if tail.size else None
