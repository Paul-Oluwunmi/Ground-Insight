"""
Forecast-origin features for the tree-based model (Random Forest).

Why "changes", not levels
-------------------------
A tree can only output values it saw in training, so a tree that predicts the
*level* can never forecast a level above the training maximum or below the
training minimum. Here every model predicts the CHANGE from the forecast origin
(``level_{t+k} - level_t``) and every level-like feature is also expressed
relative to the origin level. The forecast is then ``level_t + predicted change``,
which can reach levels never seen in training.

Features at origin day ``t`` (all known when the forecast is issued). The lags and
windows come from the settings (defaults in ``constants.py``):
- ``chg_Nd``   level_t minus the level N days earlier
- ``anomN``    level_t minus the mean of the last N days
- ``sin_doy``, ``cos_doy``  time of year
- ``rain_1`` and ``rain_Nd``  recent rainfall (mm/day), only when used

Gaps: lags are calendar days. Gaps of up to ``settings.max_gap_days`` are bridged
by linear interpolation for the *features only*; targets always use observed
levels. Rainfall is never filled with zero: a missing rainfall day is missing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .constants import DAYS_PER_YEAR, RAIN_FEATURE_MIN_SHARE
from .data_prep import calendar_grid, rain_traces, recent_rain_fill
from .settings import ForecastSettings, resolve


@dataclass
class OriginData:
    """Training series on a gap-free daily calendar."""

    index: pd.DatetimeIndex
    level: np.ndarray  # observed levels, NaN where not observed
    level_f: np.ndarray  # level with short gaps interpolated (features only)
    rain: Optional[np.ndarray]  # observed rainfall, NaN where not observed
    rain_fill: Optional[float]  # mean observed rainfall of the last days
    rain_paths: Optional[np.ndarray] = None  # one possible rain path per past year


def _tail_days(s: ForecastSettings) -> int:
    """History a one-step feature row needs: the longest lag or window."""
    longest = max(
        max(s.lags) + 1,
        max(s.roll_windows),
        max(s.rain_feature_windows),
        s.rain_recent_days,
    )
    return int(longest) + 1


def _bridge_short_gaps(level: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate gaps of at most ``max_gap`` days; longer gaps stay NaN."""
    filled = pd.Series(level).interpolate(limit_area="inside").to_numpy()
    missing = ~np.isfinite(level)
    out = filled.copy()
    i, n = 0, len(level)
    while i < n:
        if missing[i]:
            j = i
            while j < n and missing[j]:
                j += 1
            if j - i > max_gap:
                out[i:j] = np.nan
            i = j
        else:
            i += 1
    return out


def make_origin_data(
    train: pd.DataFrame,
    use_rainfall: bool = True,
    horizon: int = 1,
    settings: ForecastSettings = None,
) -> OriginData:
    s = resolve(settings)
    grid = calendar_grid(train, s.rainfall_column, use_rainfall)
    return OriginData(
        index=grid.index,
        level=grid.level,
        level_f=_bridge_short_gaps(grid.level, s.max_gap_days),
        rain=grid.rain,
        rain_fill=recent_rain_fill(grid.rain, s.rain_recent_days),
        rain_paths=rain_traces(grid, int(horizon)),
    )


def feature_names(use_rain: bool, settings: ForecastSettings = None) -> List[str]:
    s = resolve(settings)
    names = [f"chg_{lag}d" for lag in s.lags]
    names += [f"anom{w}" for w in s.roll_windows]
    names += ["sin_doy", "cos_doy"]
    if use_rain:
        names += ["rain_1"] + [f"rain_{w}d" for w in s.rain_feature_windows]
    return names


def origin_features(
    level_f: np.ndarray,
    rain: Optional[np.ndarray],
    dates: pd.DatetimeIndex,
    positions: np.ndarray,
    use_rain: bool,
    settings: ForecastSettings = None,
) -> np.ndarray:
    """Feature matrix (len(positions), n_features) for the given origin positions."""
    s = resolve(settings)
    pos = np.asarray(positions, dtype=int)
    n = len(level_f)
    cols = []
    for lag in s.lags:
        prev = np.full(n, np.nan)
        if lag < n:
            prev[lag:] = level_f[: n - lag]
        cols.append(level_f[pos] - prev[pos])
    lv = pd.Series(level_f)
    for w in s.roll_windows:
        roll = lv.rolling(w, min_periods=w).mean().to_numpy()
        cols.append(level_f[pos] - roll[pos])
    doy = np.asarray(dates.dayofyear, dtype=float)[pos]
    cols.append(np.sin(2.0 * np.pi * doy / DAYS_PER_YEAR))
    cols.append(np.cos(2.0 * np.pi * doy / DAYS_PER_YEAR))
    if use_rain:
        r = pd.Series(rain)
        cols.append(r.to_numpy()[pos])
        for w in s.rain_feature_windows:
            need = max(1, int(round(RAIN_FEATURE_MIN_SHARE * w)))
            cols.append(r.rolling(w, min_periods=need).mean().to_numpy()[pos])
    return np.column_stack(cols).astype(float)


def training_set(
    od: OriginData,
    lead: int,
    use_rain: bool,
    settings: ForecastSettings = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    (X, y) for predicting ``level_{t+lead} - level_t`` from features at origin t.

    Rows are kept only when the origin level, the target level and every feature
    are all observed (or short-gap interpolated for features).
    """
    s = resolve(settings)
    n = len(od.level)
    if n <= lead:
        return np.empty((0, len(feature_names(use_rain, s)))), np.empty(0)
    pos = np.arange(0, n - lead)
    X = origin_features(od.level_f, od.rain, od.index, pos, use_rain, s)
    y = od.level[pos + lead] - od.level[pos]
    ok = np.isfinite(od.level[pos]) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return X[ok], y[ok]


def choose_features(
    od: OriginData, min_rows: int, settings: ForecastSettings = None
) -> Tuple[np.ndarray, np.ndarray, List[str], bool, str]:
    """
    One-day-ahead training matrix. Uses rainfall features when rainfall was
    observed recently and enough complete rows exist; otherwise falls back to
    level-only features and says why.
    """
    s = resolve(settings)
    note = ""
    has_future = od.rain_paths is not None
    if od.rain is not None and od.rain_fill is not None and has_future:
        X, y = training_set(od, 1, True, s)
        if len(y) >= min_rows:
            return X, y, feature_names(True, s), True, note
        note = "Rainfall features dropped: too few days with complete rainfall history."
    elif od.rain is not None and od.rain_fill is None:
        note = (
            "Rainfall features dropped: no rainfall observed in the last "
            f"{s.rain_recent_days} days."
        )
    elif od.rain is not None:
        note = "Rainfall features dropped: no earlier year has complete rainfall for the forecast dates."
    X, y = training_set(od, 1, False, s)
    return X, y, feature_names(False, s), False, note


def _rain_with_fill(od: OriginData, s: ForecastSettings) -> np.ndarray:
    """Rainfall with unobserved recent days replaced by the recent average."""
    filled = np.where(np.isfinite(od.rain), od.rain, od.rain_fill)
    keep = len(filled) - s.rain_recent_days
    if keep > 0:
        filled[:keep] = od.rain[:keep]
    return filled


def rollout(
    od: OriginData,
    use_rain: bool,
    predict_change: Callable[[np.ndarray], np.ndarray],
    horizon: int,
    settings: ForecastSettings = None,
) -> np.ndarray:
    """
    Recursive one-day-ahead forecast of the level.

    Each step predicts the change from the previous day, adds it to the level,
    and feeds the new level (and the rainfall for that date) back in. With
    rainfall, the roll-out is repeated for every possible rain path (one per past
    year) and the results are averaged. ``predict_change`` takes a matrix with one
    row per path and returns one predicted change per row.
    """
    s = resolve(settings)
    tail = _tail_days(s)
    paths = od.rain_paths if use_rain else None
    n_paths = len(paths) if paths is not None else 1
    lv = [list(od.level_f[-tail:]) for _ in range(n_paths)]
    if use_rain:
        base_rain = list(_rain_with_fill(od, s)[-tail:])
        rn = [list(base_rain) for _ in range(n_paths)]
    else:
        rn = None
    dates = list(od.index[-tail:])
    preds = np.empty((n_paths, horizon), dtype=float)
    for step_no in range(1, horizon + 1):
        idx = pd.DatetimeIndex(dates)
        rows = []
        for i in range(n_paths):
            X = origin_features(
                np.asarray(lv[i]),
                np.asarray(rn[i]) if rn is not None else None,
                idx,
                np.array([len(lv[i]) - 1]),
                use_rain,
                s,
            )
            if not np.all(np.isfinite(X)):
                raise ValueError(
                    f"Recent data has a gap longer than {s.max_gap_days} days; "
                    "cannot build forecast features."
                )
            rows.append(X[0])
        changes = np.asarray(predict_change(np.vstack(rows)), dtype=float).reshape(-1)
        for i in range(n_paths):
            new_level = lv[i][-1] + float(changes[i])
            preds[i, step_no - 1] = new_level
            lv[i].append(new_level)
            if rn is not None:
                rn[i].append(float(paths[i][step_no]))
        dates.append(dates[-1] + pd.Timedelta(days=1))
    return preds.mean(axis=0)
