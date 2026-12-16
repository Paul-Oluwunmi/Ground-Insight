"""
Static Plots Data Processing
=============================

Functions for data preprocessing and interval calculation.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl

from src.data_loading.utils import polars_to_pandas

from .constants import (
    GW_INTERVAL_ORDER,
    RAIN_INTERVAL_ORDER,
    RAINFALL_COLUMN,
    RESAMPLE_RULES,
)


def preprocess_data_for_speed(data: pd.DataFrame) -> pd.DataFrame:
    """Preprocess data to optimize for fast plotting."""
    try:
        if not isinstance(data, pd.DataFrame):
            data = polars_to_pandas(data)
        if not pd.api.types.is_datetime64_any_dtype(data["DateTime"]):
            data = data.copy()
            data["DateTime"] = pd.to_datetime(data["DateTime"], errors="coerce")
        data = data.dropna(subset=["DateTime"]).sort_values("DateTime")
        return data.reset_index(drop=True)
    except Exception:
        return data


def _decimate(x: np.ndarray, y: np.ndarray, max_points: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_points:
        return x, y
    step = max(1, len(x) // max_points)
    return x[::step], y[::step]


def _resample_centered(
    series: pd.Series,
    rule: str,
    how: str = "mean",
) -> pd.Series:
    
    from pandas.tseries.frequencies import to_offset

    agg = series.resample(rule, label="left", closed="left")
    values = agg.sum() if how == "sum" else agg.mean()
    values = values.dropna()
    if values.empty:
        return values

    tmin, tmax = series.index.min(), series.index.max()
    offset = to_offset(rule)
    # Bin midpoints; clamp so partial final years/half-years stay on-plot
    starts = values.index
    ends = starts + offset
    mids = pd.Series(starts + (ends - starts) / 2)
    mids = mids.clip(lower=tmin, upper=tmax)

    out = pd.Series(
        values.to_numpy(),
        index=pd.DatetimeIndex(mids.to_numpy()),
        name=series.name,
    )
    return out.sort_index()

def calculate_all_intervals_for_series(
    data: Union[pd.DataFrame, pl.DataFrame],
    column: str,
    *,
    how: str = "mean",
    interval_names: Optional[Sequence[str]] = None,
    max_original: int = 2500,
    max_resampled: int = 1200,
    skip_hourly_if_rows: int = 80_000,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    
    try:
        if isinstance(data, pd.DataFrame):
            pandas_df = data[["DateTime", column]].copy()
        else:
            pandas_df = polars_to_pandas(data.select(["DateTime", column]))

        pandas_df = pandas_df.dropna().sort_values("DateTime")
        if len(pandas_df) == 0:
            return {}

        pandas_df = pandas_df.set_index("DateTime")
        series = pd.to_numeric(pandas_df[column], errors="coerce").dropna()
        if series.empty:
            return {}

        if interval_names is None:
            interval_names = (
                RAIN_INTERVAL_ORDER if how == "sum" else GW_INTERVAL_ORDER
            )

        intervals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        x0 = series.index.values
        y0 = series.to_numpy(dtype=float)
        x0, y0 = _decimate(x0, y0, max_original)
        if len(x0) and "original" in interval_names:
            intervals["original"] = (x0, y0)

        n_rows = len(series)
        for name in interval_names:
            if name == "original":
                continue
            rule = RESAMPLE_RULES.get(name)
            if not rule:
                continue
            if name == "hourly" and n_rows > skip_hourly_if_rows:
                continue
            try:
                resampled = _resample_centered(series, rule, how=how)
                if resampled.empty:
                    continue
                x = resampled.index.values
                y = resampled.to_numpy(dtype=float)
                x, y = _decimate(x, y, max_resampled)
                if len(x):
                    intervals[name] = (x, y)
            except Exception:
                continue

        return intervals
    except Exception:
        return {}


def calculate_all_intervals_for_well(
    data: Union[pd.DataFrame, pl.DataFrame],
    well_column: str,
    **kwargs,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return calculate_all_intervals_for_series(
        data, well_column, how="mean", interval_names=GW_INTERVAL_ORDER, **kwargs
    )


def series_plot_specs(data: pd.DataFrame, well_columns: Sequence[str]):
    
    specs = []
    for well in well_columns:
        if well == RAINFALL_COLUMN:
            continue
        if well not in data.columns:
            continue
        specs.append(
            {
                "column": well,
                "label": well,
                "how": "mean",
                "intervals": GW_INTERVAL_ORDER,
                "y_title": "Groundwater Level (m)",
                "value_label": "Level",
                "value_unit": "m",
            }
        )

    if RAINFALL_COLUMN in data.columns:
        specs.append(
            {
                "column": RAINFALL_COLUMN,
                "label": "Rainfall (mm_Rain)",
                "how": "sum",
                "intervals": RAIN_INTERVAL_ORDER,
                "y_title": "Rainfall (mm)",
                "value_label": "Rainfall",
                "value_unit": "mm",
            }
        )
    return specs


def _own_series_mask(data: pd.DataFrame, column: str) -> pd.Series:
   
    if column not in data.columns:
        return pd.Series(False, index=data.index)

    gw_cols = [
        c
        for c in data.columns
        if c not in ("DateTime", RAINFALL_COLUMN)
        and pd.api.types.is_numeric_dtype(data[c])
    ]
    has_rain = RAINFALL_COLUMN in data.columns

    if column == RAINFALL_COLUMN:
        if gw_cols:
            well_only = data[gw_cols].notna().any(axis=1) & data[RAINFALL_COLUMN].isna()
            empty_both = data[RAINFALL_COLUMN].isna() & ~data[gw_cols].notna().any(axis=1)
            return ~well_only & ~empty_both
        return data[RAINFALL_COLUMN].notna()

    if has_rain and gw_cols:
        rain_only = data[RAINFALL_COLUMN].notna() & ~data[gw_cols].notna().any(axis=1)
        return ~rain_only
    if has_rain:
        rain_only = data[RAINFALL_COLUMN].notna() & data[column].isna()
        return ~rain_only
    return pd.Series(True, index=data.index)


def own_series_counts(data: pd.DataFrame, column: str) -> Tuple[int, int]:
   
    if column not in data.columns:
        return 0, 0
    mask = _own_series_mask(data, column)
    series = pd.to_numeric(data.loc[mask, column], errors="coerce")
    n_valid = int(series.notna().sum())
    n_nan = int(series.isna().sum())
    return n_valid, n_nan


def get_series_for_interval(
    data: pd.DataFrame,
    column: str,
    interval: str,
    *,
    how: str = "mean",
    max_plot_points: int = 2500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    empty = (np.array([]), np.array([]), np.array([]), np.array([]))
    if column not in data.columns or "DateTime" not in data.columns:
        return empty

    mask = _own_series_mask(data, column)
    work = data.loc[mask, ["DateTime", column]].copy()
    work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=["DateTime"]).sort_values("DateTime")
    if work.empty:
        return empty

    series = work.set_index("DateTime")[column].dropna()
    if series.empty:
        return empty

    interval = interval or "original"
    if interval == "original" or interval not in RESAMPLE_RULES:
        x = series.index.to_numpy()
        y = series.to_numpy(dtype=float)
    else:
        rule = RESAMPLE_RULES[interval]
        resampled = _resample_centered(series, rule, how=how)
        if resampled.empty:
            return empty
        x = resampled.index.to_numpy()
        y = resampled.to_numpy(dtype=float)

    x_plot, y_plot = _decimate(x, y, max_plot_points)
    return x_plot, y_plot, x, y
