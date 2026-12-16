"""
Level-shift check for groundwater series (warning only).

A level shift is a sudden, lasting change in the record, for example when a
sensor is moved, re-levelled or replaced. Forecast models learn from the past, so
a shift like this makes their forecasts and bands less reliable.

Method (established, nothing invented here)
-------------------------------------------
The Pettitt (1979) non-parametric change-point test, already used elsewhere in
this project (``src.changepoint.pettitt``), applied to monthly mean levels. Monthly
means are what published groundwater change-point studies use (for example the
Piedmont Plain study, Science of the Total Environment, 2022). A shift is reported
when the test's p-value is at or below ``settings.shift_alpha`` (the usual 0.05).

A detected change is not proof of a sensor problem: the water may genuinely have
shifted (for example after a wet spell or new pumping). Published guidance is to
confirm a detected break against field notes (sensor changes, datum changes).

The check only reports; it never changes the data or the forecast.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.changepoint.pettitt import detect_pettitt

from .settings import ForecastSettings, resolve


def detect_level_shifts(
    daily: pd.DataFrame, settings: ForecastSettings = None
) -> List[Dict]:
    """
    Return a list with at most one suspected shift (the Pettitt test finds one).

    Each item: ``date`` (last month before the change), ``before`` and ``after``
    (average level before and after), ``step`` (after minus before) and
    ``p_value``.
    """
    cfg = resolve(settings)
    if "level" not in daily.columns:
        return []
    level = daily["level"].astype(float)
    monthly = level.resample("MS").mean().dropna()
    if len(monthly) < 20:  # the Pettitt routine needs at least 20 values
        return []

    result = detect_pettitt(monthly.to_numpy(), times=monthly.index.to_numpy())
    if not result.get("ok") or not np.isfinite(result.get("p_value", np.nan)):
        return []
    if result["p_value"] > cfg.shift_alpha:
        return []
    before, after = result["mean_before"], result["mean_after"]
    if not (np.isfinite(before) and np.isfinite(after)):
        return []
    return [
        {
            "date": pd.Timestamp(result["time"]),
            "before": float(before),
            "after": float(after),
            "step": float(after - before),
            "p_value": float(result["p_value"]),
        }
    ]


def describe_level_shift(shift: Dict, settings: ForecastSettings = None) -> str:
    """One plain-language sentence for a detected shift."""
    when = pd.Timestamp(shift["date"]).strftime("%B %Y")
    return (
        f"The Pettitt test finds a possible change in the average level around "
        f"{when}: from about {shift['before']:.2f} to about {shift['after']:.2f} "
        f"(p = {shift['p_value']:.3g}). This may be real or caused by a sensor change."
    )
