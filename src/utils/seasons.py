"""
New Zealand hydrological season helpers for consistent plot colouring.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import pandas as pd


SEASON_COLORS = {
    "Summer": "#FF6B35",
    "Autumn": "#8B4513",
    "Winter": "#4682B4",
    "Spring": "#32CD32",
}


def get_nz_season_with_color(date) -> Tuple[str, str]:
    """Return (season_name, colour) for a date using NZ seasons."""
    month = pd.Timestamp(date).month
    if month in (12, 1, 2):
        return "Summer", SEASON_COLORS["Summer"]
    if month in (3, 4, 5):
        return "Autumn", SEASON_COLORS["Autumn"]
    if month in (6, 7, 8):
        return "Winter", SEASON_COLORS["Winter"]
    return "Spring", SEASON_COLORS["Spring"]


def season_labels(dates: Iterable) -> List[str]:
    """Plain season names for hover customdata (vectorised)."""
    months = pd.to_datetime(pd.Index(list(dates))).month
    labels = pd.Series("Spring", index=range(len(months)))
    labels.loc[months.isin([12, 1, 2])] = "Summer"
    labels.loc[months.isin([3, 4, 5])] = "Autumn"
    labels.loc[months.isin([6, 7, 8])] = "Winter"
    return labels.tolist()


def season_hover_html(dates: Iterable) -> List[str]:
    """Coloured HTML season labels for Plotly hover (vectorised)."""
    names = season_labels(dates)
    return [
        f'<span style="color:{SEASON_COLORS[name]}">{name}</span>' for name in names
    ]


def add_season_backgrounds(fig, x_index, y0=None, y1=None, opacity: float = 0.08):
    """
    Add light NZ-season background strips across a time axis.

    Uses month blocks rather than every day for performance.
    """
    if x_index is None or len(x_index) == 0:
        return fig

    idx = pd.DatetimeIndex(pd.to_datetime(list(x_index)))
    if len(idx) == 0:
        return fig

    # Build contiguous month segments
    months = idx.to_period("M").unique()
    for period in months:
        start = period.to_timestamp(how="start")
        end = period.to_timestamp(how="end")
        # clip to data range
        start = max(start, idx.min())
        end = min(end, idx.max())
        if start > end:
            continue
        season, color = get_nz_season_with_color(start)
        # convert hex to rgba-ish via fillcolor with opacity using Plotly's form
        # Plotly accepts hex; use opacity on shape
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor=color,
            opacity=opacity,
            line_width=0,
            layer="below",
            annotation_text="",
        )
    return fig
