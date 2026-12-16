"""
Subplot Data Processing
========================

Same resampling rules and mid-period placement as static interactive plots.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.data_loading.utils import polars_to_pandas
from src.plotting.static_plots.constants import RAINFALL_COLUMN, RESAMPLE_RULES
from src.plotting.static_plots.data_processing import (
    _resample_centered,
    preprocess_data_for_speed,
)

from .cache import cache_resampled_data, get_cached_resampled_data

MAX_PLOT_POINTS = 2500


def to_pandas_frame(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data
    else:
        df = polars_to_pandas(data)
    return preprocess_data_for_speed(df)


def decimate_frame(df: pd.DataFrame, max_points: int = MAX_PLOT_POINTS) -> pd.DataFrame:
    n = len(df)
    if n <= max_points:
        return df
    idx = np.linspace(0, n - 1, max_points).astype(int)
    return df.iloc[idx].reset_index(drop=True)


def series_options(data: pd.DataFrame, well_columns: List[str]) -> list:
    opts = [{"label": w, "value": w} for w in well_columns if w in data.columns and w != RAINFALL_COLUMN]
    if RAINFALL_COLUMN in data.columns:
        opts.append({"label": "Rainfall (mm_Rain)", "value": RAINFALL_COLUMN})
    return opts


def resample_data_optimized(
    data: pd.DataFrame,
    well_columns: List[str],
    interval: str,
    *,
    max_points: int = MAX_PLOT_POINTS,
) -> pd.DataFrame:
    
    try:
        data = preprocess_data_for_speed(data)
        # Version tag so older thinned "original" cache entries are not reused.
        data_hash = str(
            hash((data.shape, tuple(data.columns), interval, max_points, "orig-full-v2"))
        )
        cached = get_cached_resampled_data(interval, data_hash)
        if cached is not None:
            return cached

        cols = [c for c in well_columns if c in data.columns and c != RAINFALL_COLUMN]
        if RAINFALL_COLUMN in data.columns:
            cols = cols + [RAINFALL_COLUMN]

        if interval == "original" or interval not in RESAMPLE_RULES:
            # Keep every original sample — do not thin/decimate (that looks resampled).
            keep = ["DateTime"] + [c for c in cols if c in data.columns]
            out = data[keep].copy()
            cache_resampled_data(interval, data_hash, out)
            return out

        rule = RESAMPLE_RULES[interval]
        indexed = data.set_index("DateTime")
        pieces = []
        for col in cols:
            if col not in indexed.columns:
                continue
            series = pd.to_numeric(indexed[col], errors="coerce").dropna()
            if series.empty:
                continue
            how = "sum" if col == RAINFALL_COLUMN else "mean"
            # Skip hourly on very long records (same policy as static)
            if interval == "hourly" and len(series) > 80_000:
                continue
            resampled = _resample_centered(series, rule, how=how)
            if resampled.empty:
                continue
            pieces.append(resampled.rename(col))

        if not pieces:
            out = decimate_frame(data[["DateTime"] + cols], max_points)
            cache_resampled_data(interval, data_hash, out)
            return out

        joined = pd.concat(pieces, axis=1, join="outer").sort_index()
        joined = joined.reset_index().rename(columns={"index": "DateTime"})
        if "DateTime" not in joined.columns:
            joined = joined.rename(columns={joined.columns[0]: "DateTime"})
        out = decimate_frame(joined, max_points)
        cache_resampled_data(interval, data_hash, out)
        return out
    except Exception as exc:
        print(f"Error in optimized resampling: {exc}")
        return decimate_frame(preprocess_data_for_speed(data), max_points)
