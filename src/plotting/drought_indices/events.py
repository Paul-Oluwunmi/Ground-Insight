"""
Drought-event detection and monthly aggregation helpers.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .constants import EVENT_MIN_DURATION_DAYS, EVENT_THRESHOLD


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
    min_duration_days: int = EVENT_MIN_DURATION_DAYS,
) -> List[Dict]:
    """
    Find contiguous runs where the index is at or below `threshold`.

    Default: index ≤ −1.0 for at least 7 days.

    Each event reports:
    - duration_days
    - min_index / mean_index
    - intensity = |min_index| (peak deficit magnitude)
    - severity = sum of (threshold − index) over days below threshold (deficit area)
    - severity_class from min_index (moderate / severe / extreme)
    - recovery_days = days from event end until index first returns to ≥ 0
      (NaN if recovery not observed in the series)
    """
    # Keep calendar gaps explicit: reindex to daily so missing days break events
    # instead of silently joining across holes.
    clean = index.dropna().sort_index()
    if clean.empty:
        return []
    full = clean.asfreq("D")
    below = full <= threshold

    events: List[Dict] = []
    in_event = False
    start = None
    for ts, is_dry in below.items():
        # Treat missing index days as event breaks (cannot confirm drought).
        if pd.isna(full.loc[ts]):
            if in_event and start is not None:
                end = ts - pd.Timedelta(days=1)
                _maybe_append_event(events, clean, full, start, end, threshold, min_duration_days)
                in_event = False
                start = None
            continue

        if bool(is_dry) and not in_event:
            in_event = True
            start = ts
        elif (not bool(is_dry)) and in_event:
            end = ts - pd.Timedelta(days=1)
            _maybe_append_event(events, clean, full, start, end, threshold, min_duration_days)
            in_event = False
            start = None

    if in_event and start is not None:
        end = full.index[-1]
        while end >= start and pd.isna(full.loc[end]):
            end = end - pd.Timedelta(days=1)
        _maybe_append_event(events, clean, full, start, end, threshold, min_duration_days)

    # Recovery after each confirmed event
    for ev in events:
        ev["recovery_days"] = _recovery_days(full, ev["end"])
    return events


def _maybe_append_event(events, clean, full, start, end, threshold, min_duration_days):
    if start is None or end is None or end < start:
        return
    duration = (end - start).days + 1
    if duration < min_duration_days:
        return
    window = full.loc[start:end].dropna()
    if window.empty:
        return
    min_idx = float(window.min())
    mean_idx = float(window.mean())
    # Severity = cumulative deficit below the event threshold
    deficit = (threshold - window).clip(lower=0.0)
    severity = float(deficit.sum())
    events.append(
        {
            "start": start,
            "end": end,
            "duration_days": int(duration),
            "min_index": min_idx,
            "mean_index": mean_idx,
            "intensity": float(abs(min_idx)),
            "severity": severity,
            "severity_class": severity_class(min_idx),
            "recovery_days": None,  # filled later
        }
    )


def _recovery_days(full: pd.Series, event_end: pd.Timestamp) -> Optional[int]:
    """Days from event_end until index first reaches ≥ 0; None if never."""
    after = full.loc[event_end + pd.Timedelta(days=1) :]
    if after.empty:
        return None
    for ts, val in after.items():
        if pd.isna(val):
            continue
        if val >= 0.0:
            return int((ts - event_end).days)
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
                min_duration_days=EVENT_MIN_DURATION_DAYS,
            )
        ),
    }
    if extra:
        base.update(extra)
    return base
