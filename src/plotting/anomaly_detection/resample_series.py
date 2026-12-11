"""Temporal aggregation helpers for anomaly / change-point views."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


FREQ_OPTIONS = {
    "raw": None,
    "D": "D",
    "W": "W",
    "ME": "ME",
}


def aggregate_series(
    times,
    values,
    freq: Optional[str] = "D",
    how: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate a series to ``freq`` (pandas offset), or return raw if freq is None/'raw'.
    """
    y = np.asarray(values, dtype=float)
    t = pd.to_datetime(times)
    if freq in (None, "", "raw"):
        mask = np.isfinite(y)
        return np.asarray(t)[mask], y[mask]

    s = pd.Series(y, index=t)
    if how == "sum":
        agg = s.resample(freq).sum()
    elif how == "median":
        agg = s.resample(freq).median()
    else:
        agg = s.resample(freq).mean()
    agg = agg.dropna()
    return agg.index.to_numpy(), agg.to_numpy(dtype=float)
