"""Prepare groundwater frames for clustering."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from src.utils.seasons import get_nz_season_with_color

from .constants import ALL_SEASONS, ALL_WELLS, ALL_YEARS


def to_datetime_frame(data) -> pd.DataFrame:
    """Return a copy with DateTime as the index."""
    if data is None:
        raise ValueError("No groundwater data loaded.")
    if hasattr(data, "to_pandas"):
        data = data.to_pandas()
    frame = pd.DataFrame(data).copy()
    if "DateTime" in frame.columns:
        frame["DateTime"] = pd.to_datetime(frame["DateTime"], errors="coerce")
        frame = frame.dropna(subset=["DateTime"]).set_index("DateTime")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DateTime column or datetime index.")
    return frame.sort_index()


def selected_wells(well_columns: Sequence[str], wells) -> List[str]:
    """Resolve All wells / multi-select / single well into column names."""
    available = [w for w in well_columns if w]
    if wells in (None, ALL_WELLS, "", []):
        return list(available)
    if isinstance(wells, str):
        return [wells] if wells in available else list(available)
    if ALL_WELLS in list(wells):
        return list(available)
    chosen = [w for w in wells if w in available]
    return chosen or list(available)


def filter_frame(
    frame: pd.DataFrame,
    wells: Sequence[str],
    *,
    start=None,
    end=None,
    year=None,
    season=None,
    resample_freq: str = "D",
    use_rolling_mean: bool = True,
    rolling_window: int = 7,
    include_rainfall: bool = False,
) -> pd.DataFrame:
    """Slice, resample, and optionally smooth selected wells."""
    cols = [w for w in wells if w in frame.columns]
    if include_rainfall and "mm_Rain" in frame.columns:
        cols = cols + ["mm_Rain"]
    work = frame[cols].copy()

    if start:
        work = work.loc[work.index >= pd.Timestamp(start)]
    if end:
        work = work.loc[work.index <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]
    if year not in (None, "", ALL_YEARS):
        work = work.loc[work.index.year == int(year)]
    if season not in (None, "", ALL_SEASONS):
        labels = [get_nz_season_with_color(ts)[0] for ts in work.index]
        work = work.loc[np.array(labels) == season]

    if work.empty:
        return work

    freq = resample_freq or "D"
    if freq == "M":
        freq = "ME"
    agg = {c: "mean" for c in work.columns if c != "mm_Rain"}
    if "mm_Rain" in work.columns:
        agg["mm_Rain"] = "sum"
    work = work.resample(freq).agg(agg)

    if use_rolling_mean and rolling_window and int(rolling_window) > 1:
        window = int(rolling_window)
        for col in work.columns:
            if col == "mm_Rain":
                continue
            work[col] = work[col].rolling(window=window, min_periods=max(1, window // 2)).mean()

    return work.dropna(how="all")


def year_options(frame: pd.DataFrame) -> List[dict]:
    years = sorted({int(y) for y in pd.DatetimeIndex(frame.index).year})
    return [{"label": "All years", "value": ALL_YEARS}] + [
        {"label": str(y), "value": str(y)} for y in years
    ]


def date_bounds(frame: pd.DataFrame):
    idx = pd.DatetimeIndex(frame.index)
    if len(idx) == 0:
        return None, None
    return idx.min().date().isoformat(), idx.max().date().isoformat()
