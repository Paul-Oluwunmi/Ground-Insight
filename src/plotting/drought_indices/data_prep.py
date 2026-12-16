"""
Shared data preparation for drought indices.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager

import pandas as pd

from src.data_loading.utils import polars_to_pandas

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    MIN_MONTH_COVERAGE_GW,
    MIN_MONTH_COVERAGE_RAIN,
)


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


def _monthly_from_daily(
    daily: pd.Series, how: str, min_coverage: float
) -> pd.Series:
    """
    Aggregate a daily series (NaN = no data) to calendar months.

    A month is kept only if at least `min_coverage` of its days have data;
    otherwise it is NaN (never zero). For sums, partially observed months are
    scaled up to the full month length. Index = month end.
    """
    obs = daily.notna().groupby(daily.index.to_period("M")).sum()
    if how == "sum":
        agg = daily.groupby(daily.index.to_period("M")).sum(min_count=1)
    else:
        agg = daily.groupby(daily.index.to_period("M")).mean()
    dim = pd.Series(obs.index.days_in_month, index=obs.index)
    coverage = obs / dim
    if how == "sum":
        agg = agg * (dim / obs.where(obs > 0))
    agg = agg.where(coverage >= min_coverage)
    full = pd.period_range(agg.index.min(), agg.index.max(), freq="M")
    agg = agg.reindex(full)
    agg.index = agg.index.to_timestamp(how="end").normalize()
    return agg.astype(float)


def groundwater_monthly(
    df: pd.DataFrame, column: str, min_coverage: float = MIN_MONTH_COVERAGE_GW
) -> pd.Series:
    """Monthly mean groundwater level (months with too little data -> NaN)."""
    s = (
        df[["DateTime", column]]
        .dropna(subset=[column])
        .set_index("DateTime")[column]
        .astype(float)
    )
    if s.empty:
        raise ValueError(f"No valid values for column '{column}'")
    daily = s.resample("D").mean()
    monthly = _monthly_from_daily(daily, "mean", min_coverage)
    if monthly.notna().sum() == 0:
        raise ValueError(f"Could not build a monthly series for '{column}'")
    return monthly


def rainfall_monthly(
    df: pd.DataFrame,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
    min_coverage: float = MIN_MONTH_COVERAGE_RAIN,
) -> pd.Series:
    """
    Monthly rainfall totals (mm). Days without data are NOT treated as zero:
    months with too little coverage become NaN.
    """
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
    daily = (
        rain.set_index("DateTime")[rainfall_column]
        .astype(float)
        .resample("D")
        .sum(min_count=1)
    )
    monthly = _monthly_from_daily(daily, "sum", min_coverage)
    if monthly.notna().sum() == 0:
        raise ValueError(
            "No month has enough rainfall coverage "
            f"(need ≥ {int(min_coverage * 100)}% of days with data)."
        )
    return monthly


def rolling_months(monthly: pd.Series, timescale_months: int, how: str) -> pd.Series:
    """
    Aggregate over `timescale_months` consecutive calendar months.

    Only complete windows are used (a missing month makes the window NaN).
    """
    k = int(timescale_months)
    roll = monthly.rolling(k, min_periods=k)
    out = roll.sum() if how == "sum" else roll.mean()
    return out.dropna()
