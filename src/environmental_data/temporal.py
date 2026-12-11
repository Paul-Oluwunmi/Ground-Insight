"""
Temporal alignment and resampling for environmental datasets / series.
"""

from __future__ import annotations

from typing import Optional, Union

import pandas as pd

from .coords import find_coord


def align_to_time_index(
    series: pd.Series,
    target_index: pd.DatetimeIndex,
    method: str = "nearest",
    tolerance: Optional[Union[str, pd.Timedelta]] = None,
) -> pd.Series:
    """
    Reindex a time series onto ``target_index``.

    method : 'nearest' | 'ffill' | 'bfill' | None (exact only)
    """
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    tol = pd.Timedelta(tolerance) if isinstance(tolerance, str) else tolerance
    if method is None:
        return s.reindex(target_index)
    if method == "nearest":
        return s.reindex(target_index, method="nearest", tolerance=tol)
    if method in {"ffill", "bfill"}:
        return s.reindex(target_index, method=method)
    raise ValueError(f"Unknown alignment method '{method}'")


def resample_series(
    series: pd.Series,
    freq: str = "D",
    how: str = "mean",
) -> pd.Series:
    """
    Resample a pandas Series to ``freq``.

    how : 'mean' | 'sum' | 'min' | 'max' | 'median'
    """
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    agg = {
        "mean": "mean",
        "sum": "sum",
        "min": "min",
        "max": "max",
        "median": "median",
    }.get(how)
    if agg is None:
        raise ValueError(f"Unknown resample how='{how}'")
    return getattr(s.resample(freq), agg)()


def select_time_range(ds, start=None, end=None, time_name: Optional[str] = None):
    """Slice an xarray dataset/dataarray along its time coordinate."""
    time_name = time_name or find_coord(ds, "time")
    if time_name is None:
        raise ValueError("No time coordinate found for temporal selection")
    indexer = {}
    if start is not None or end is not None:
        indexer[time_name] = slice(start, end)
    return ds.sel(**indexer) if indexer else ds
