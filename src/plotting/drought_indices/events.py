"""
Drought-event detection and monthly aggregation helpers (monthly index values).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .constants import EVENT_MIN_DURATION_MONTHS, EVENT_THRESHOLD


def severity_class(min_index: float) -> str:
    """McKee-style class from the event minimum index."""
    if min_index <= -2.0:
        return "extreme"
    if min_index <= -1.5:
        return "severe"
    if min_index <= -1.0:
        return "moderate"
    return "mild"


def extract_drought_events(
    index: pd.Series,
    threshold: float = EVENT_THRESHOLD,
    min_duration_months: int = EVENT_MIN_DURATION_MONTHS,
) -> List[Dict]:
    """
    Find runs of consecutive calendar months with index at or below `threshold`.

    Default: index ≤ −1.0 for at least 1 month. A missing month breaks an event
    (drought cannot be confirmed across a gap).

    Each event reports:
    - start / end (first day of first month, last day of last month)
    - duration_months and duration_days
    - min_index / mean_index
    - intensity = |min_index| (peak deficit magnitude)
    - severity = sum of (threshold − index) over months below threshold
    - severity_class from min_index (moderate / severe / extreme)
    - recovery_months = months from event end until the index first returns to ≥ 0
      (None if recovery is not observed or a data gap comes first)
    """
    clean = index.dropna().sort_index()
    if clean.empty:
        return []
    monthly = clean.groupby(clean.index.to_period("M")).mean()
    full = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))

    events: List[Dict] = []
    periods = list(full.index)
    values = full.values
    i = 0
    n = len(values)
    while i < n:
        if not np.isnan(values[i]) and values[i] <= threshold:
            j = i
            while j + 1 < n and not np.isnan(values[j + 1]) and values[j + 1] <= threshold:
                j += 1
            duration = j - i + 1
            if duration >= min_duration_months:
                window = values[i : j + 1]
                start = periods[i].start_time
                end = periods[j].end_time.normalize()
                min_idx = float(window.min())
                events.append(
                    {
                        "start": start,
                        "end": end,
                        "duration_months": int(duration),
                        "duration_days": int((end - start).days + 1),
                        "min_index": min_idx,
                        "mean_index": float(window.mean()),
                        "intensity": float(abs(min_idx)),
                        "severity": float((threshold - window).clip(min=0.0).sum()),
                        "severity_class": severity_class(min_idx),
                        "recovery_months": _recovery_months(values, j),
                    }
                )
            i = j + 1
        else:
            i += 1
    return events


def _recovery_months(values: np.ndarray, event_end_pos: int) -> Optional[int]:
    """Months after the event's last month until the index first reaches ≥ 0."""
    for k in range(event_end_pos + 1, len(values)):
        v = values[k]
        if np.isnan(v):
            return None
        if v >= 0.0:
            return int(k - event_end_pos)
    return None


def monthly_index_matrix(index: pd.Series) -> pd.DataFrame:
    """Pivot index into year × month means for heatmap display."""
    clean = index.dropna().copy()
    if clean.empty:
        return pd.DataFrame()
    frame = clean.to_frame("value")
    frame["year"] = frame.index.year
    frame["month"] = frame.index.month
    return frame.pivot_table(
        index="year", columns="month", values="value", aggfunc="mean"
    )


def summarise_index(
    index: pd.Series,
    index_type: str,
    source: str,
    timescale_months: int,
    extra: Optional[Dict] = None,
) -> Dict:
    """Build a small summary dict for UI tables."""
    clean = index.dropna()
    base = {
        "index_type": index_type,
        "source": source,
        "timescale_months": timescale_months,
        "n": int(len(clean)),
        "mean": float(clean.mean()) if len(clean) else np.nan,
        "min": float(clean.min()) if len(clean) else np.nan,
        "max": float(clean.max()) if len(clean) else np.nan,
        "pct_moderate_drought": (
            float((clean <= -1.0).mean() * 100) if len(clean) else np.nan
        ),
        "pct_severe_drought": (
            float((clean <= -1.5).mean() * 100) if len(clean) else np.nan
        ),
        "pct_extreme_drought": (
            float((clean <= -2.0).mean() * 100) if len(clean) else np.nan
        ),
        "n_events_le_minus1": len(
            extract_drought_events(
                clean,
                threshold=EVENT_THRESHOLD,
                min_duration_months=EVENT_MIN_DURATION_MONTHS,
            )
        ),
    }
    if extra:
        base.update(extra)
    return base
