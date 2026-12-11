"""
Shared data preparation for drought indices.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import pandas as pd

from src.data_loading.utils import polars_to_pandas

from .constants import DEFAULT_RAINFALL_COLUMN


@contextmanager
def silence_spei_info_logs():
    """Suppress spei INFO lines such as 'Using groupby fit by frequency method'."""

    class _DropGroupbyFit(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "Using groupby fit by frequency method" not in record.getMessage()

    drop_filter = _DropGroupbyFit()
    root_logger = logging.getLogger()
    root_logger.addFilter(drop_filter)
    try:
        yield
    finally:
        root_logger.removeFilter(drop_filter)


def to_pandas_frame(data) -> pd.DataFrame:
    """Accept pandas or polars and return a sorted pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        df = polars_to_pandas(data)
    if "DateTime" not in df.columns:
        raise ValueError("Data must contain a DateTime column")
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    return df.dropna(subset=["DateTime"]).sort_values("DateTime")


def daily_series(df: pd.DataFrame, column: str, how: str = "mean") -> pd.Series:
    """Resample a column to a daily Series indexed by date."""
    s = (
        df[["DateTime", column]]
        .dropna(subset=[column])
        .set_index("DateTime")[column]
        .astype(float)
    )
    if s.empty:
        raise ValueError(f"No valid values for column '{column}'")
    if how == "sum":
        daily = s.resample("D").sum(min_count=1).fillna(0.0)
    else:
        daily = s.resample("D").mean().dropna()
    if daily.empty:
        raise ValueError(f"Could not build a daily series for '{column}'")
    return daily


def rainfall_daily(
    df: pd.DataFrame,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.Series:
    """Daily rainfall totals (mm). Missing days become 0 after resampling."""
    if rainfall_column not in df.columns:
        raise ValueError(
            f"Rainfall column '{rainfall_column}' not found. "
            "Load rainfall data before computing rainfall drought indices."
        )
    rain = df[["DateTime", rainfall_column]].copy()
    rain[rainfall_column] = pd.to_numeric(rain[rainfall_column], errors="coerce")
    rain = rain.dropna(subset=[rainfall_column])
    if rain.empty:
        raise ValueError("Rainfall column has no valid values")
    return (
        rain.set_index("DateTime")[rainfall_column]
        .astype(float)
        .resample("D")
        .sum(min_count=1)
        .fillna(0.0)
    )
