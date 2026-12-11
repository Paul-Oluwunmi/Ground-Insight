"""
Daily series construction and time-ordered hold-out splits for forecasting.
"""

from __future__ import annotations

from typing import Tuple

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
    Split the last `horizon` days as the test set (strictly time-ordered).

    Requires at least MIN_TRAIN_AFTER_HOLDOUT daily train points after the split.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    min_length = horizon + MIN_TRAIN_AFTER_HOLDOUT
    if len(series) <= min_length:
        raise ValueError(
            f"Series too short for horizon={horizon} "
            f"(length={len(series)}; need > {min_length})"
        )
    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]
    return train, test
