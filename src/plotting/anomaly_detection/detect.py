"""
Anomaly flags for a 1-D series.

Default UI: Z-Score (±2σ upper/lower), Modified Z-Score, Rate-of-Change.
Other detectors remain for parked/advanced use.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .constants import (
    CORE_METHODS,
    IQR_MULTIPLIER,
    LEVEL_METHODS,
    MODIFIED_Z_SCALE,
    MODIFIED_Z_THRESHOLD,
    PRIMARY_METHOD,
    RATE_OF_CHANGE_PERCENTILE,
    ROLLING_MIN_POINTS,
    ROLLING_Z_THRESHOLD,
    SEASONAL_MIN_DAILY,
    SEASONAL_MIN_POINTS,
    SEASONAL_RESID_Z,
    ZSCORE_THRESHOLD,
)


def detect_anomalies(
    values: np.ndarray,
    times: Optional[np.ndarray] = None,
) -> Dict:
    """
    Run detectors on ``values``.

    Returns a dict with:
    - masks: {method_name: bool array}
    - z_scores: signed z-scores (for upper/lower badges)
    - modified_z: signed modified z-scores
    - stats: mean, std, median, thresholds used
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    masks: Dict[str, np.ndarray] = {}

    mean_y = float(np.nanmean(y))
    std_y = float(np.nanstd(y))
    if std_y > 0 and np.isfinite(std_y):
        z_scores = (y - mean_y) / std_y
        masks["Z-Score"] = np.abs(z_scores) > ZSCORE_THRESHOLD
    else:
        z_scores = np.zeros(n, dtype=float)
        masks["Z-Score"] = np.zeros(n, dtype=bool)

    q1 = float(np.nanpercentile(y, 25))
    q3 = float(np.nanpercentile(y, 75))
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr
    masks["IQR"] = (y < lower) | (y > upper)

    median_y = float(np.nanmedian(y))
    mad = float(np.nanmedian(np.abs(y - median_y)))
    if mad > 0:
        modified_z = MODIFIED_Z_SCALE * (y - median_y) / mad
        masks["Modified Z-Score"] = np.abs(modified_z) > MODIFIED_Z_THRESHOLD
    else:
        modified_z = np.zeros(n, dtype=float)
        masks["Modified Z-Score"] = np.zeros(n, dtype=bool)

    gap_steps_skipped = 0
    if n > 1:
        rate = np.abs(np.diff(y))
        valid_step = _regular_steps(times, n)
        gap_steps_skipped = int((~valid_step).sum())
        if valid_step.any():
            change_threshold = float(
                np.nanpercentile(rate[valid_step], RATE_OF_CHANGE_PERCENTILE)
            )
            flagged = valid_step & (rate > change_threshold)
        else:
            change_threshold = float("nan")
            flagged = np.zeros(n - 1, dtype=bool)
        masks["Rate-of-Change"] = np.concatenate([[False], flagged])
    else:
        change_threshold = float("nan")
        masks["Rate-of-Change"] = np.zeros(n, dtype=bool)

    if n > ROLLING_MIN_POINTS:
        window = min(30, n // 3)
        y_series = pd.Series(y)
        rolling_mean = y_series.rolling(window=window, center=True).mean().bfill().ffill()
        rolling_std = y_series.rolling(window=window, center=True).std()
        rolling_std = rolling_std.fillna(rolling_std.mean())
        rolling_z = np.abs((y - rolling_mean.values) / rolling_std.values)
        masks["Rolling Statistics"] = rolling_z > ROLLING_Z_THRESHOLD
    else:
        masks["Rolling Statistics"] = np.zeros(n, dtype=bool)

    masks["Seasonal Analysis"] = _seasonal_mask(y, times)

    z_upper = mean_y + ZSCORE_THRESHOLD * std_y if std_y > 0 else float("nan")
    z_lower = mean_y - ZSCORE_THRESHOLD * std_y if std_y > 0 else float("nan")
    mz_fence = (MODIFIED_Z_THRESHOLD / MODIFIED_Z_SCALE) * mad if mad > 0 else float("nan")

    return {
        "masks": masks,
        "z_scores": z_scores,
        "modified_z": modified_z,
        "stats": {
            "mean": mean_y,
            "std": std_y,
            "median": median_y,
            "mad": mad,
            "q1": q1,
            "q3": q3,
            "z_threshold": ZSCORE_THRESHOLD,
            "z_upper": z_upper,
            "z_lower": z_lower,
            "modified_z_threshold": MODIFIED_Z_THRESHOLD,
            "modified_z_scale": MODIFIED_Z_SCALE,
            "mz_upper": median_y + mz_fence if mad > 0 else float("nan"),
            "mz_lower": median_y - mz_fence if mad > 0 else float("nan"),
            "iqr_lower": lower,
            "iqr_upper": upper,
            "rate_of_change_threshold": change_threshold,
            "rate_of_change_gap_steps_skipped": gap_steps_skipped,
            "primary_method": PRIMARY_METHOD,
            "n": n,
            "n_primary": int(masks[PRIMARY_METHOD].sum()),
        },
    }


def _regular_steps(times, n: int) -> np.ndarray:
    """
    Boolean array (length n-1): True where the step between consecutive points
    spans a normal sampling interval.

    Steps that cross a data gap (longer than 1.5x the median spacing) are False so
    a change measured over several missing days is not treated as one-step jump.
    If most steps would be dropped (irregular sampling by nature), all are kept.
    """
    ok = np.ones(max(n - 1, 0), dtype=bool)
    if times is None or n < 3:
        return ok
    try:
        t = pd.DatetimeIndex(pd.to_datetime(times)).asi8.astype(float)
    except Exception:
        return ok
    dt = np.diff(t)
    if len(dt) != n - 1 or not np.all(dt > 0):
        return ok
    median_dt = float(np.median(dt))
    regular = dt <= 1.5 * median_dt
    if regular.mean() < 0.5:
        return ok
    return regular


def _seasonal_mask(y: np.ndarray, times) -> np.ndarray:
    """Flag points far from the day-of-year climatology (no statsmodels)."""
    n = len(y)
    out = np.zeros(n, dtype=bool)
    if times is None or n <= SEASONAL_MIN_POINTS or n > 8000:
        return out
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(times))
        ts = pd.Series(np.asarray(y, dtype=float), index=idx)
        daily = ts.resample("D").mean()
        if daily.notna().sum() < SEASONAL_MIN_DAILY or len(daily) > 8000:
            return out
        daily = daily.interpolate(limit_direction="both")
        doy = daily.index.dayofyear
        clim = daily.groupby(doy).transform("mean")
        resid = daily - clim
        scale = float(np.nanstd(resid.to_numpy()))
        if not np.isfinite(scale) or scale <= 0:
            return out
        flagged = resid.index[np.abs(resid.to_numpy()) > SEASONAL_RESID_Z * scale]
        if len(flagged) == 0:
            return out
        flag_vals = pd.DatetimeIndex(flagged).asi8
        x_vals = idx.asi8
        pos = np.searchsorted(x_vals, flag_vals)
        pos = np.clip(pos, 1, n - 1)
        left = pos - 1
        choose_right = np.abs(x_vals[pos] - flag_vals) < np.abs(x_vals[left] - flag_vals)
        nearest = np.where(choose_right, pos, left)
        out[nearest] = True
    except Exception:
        return np.zeros(n, dtype=bool)
    return out


def _side_and_badge(
    val: float,
    flagged: List[str],
    stats: dict,
    z_scores: np.ndarray,
    modified_z: np.ndarray,
    idx: int,
) -> Tuple[str, str, str]:
    """
    Return (side, badge, score) for a flagged point.

    side: UPPER | LOWER | JUMP
    badge: plain-language threshold confirmation
    """
    level_hit = [m for m in flagged if m in LEVEL_METHODS]

    # Prefer Z-Score for the classic ±2σ upper/lower badge when present
    if "Z-Score" in flagged:
        z = float(z_scores[idx])
        z_thr = float(stats.get("z_threshold", ZSCORE_THRESHOLD))
        upper = stats.get("z_upper")
        lower = stats.get("z_lower")
        if z > z_thr:
            return (
                "UPPER",
                f"Yes — above mean+{z_thr:g}σ ({upper:.3f})",
                f"z={z:.2f}",
            )
        if z < -z_thr:
            return (
                "LOWER",
                f"Yes — below mean−{z_thr:g}σ ({lower:.3f})",
                f"z={z:.2f}",
            )

    if "Modified Z-Score" in flagged:
        mz = float(modified_z[idx])
        mz_thr = float(stats.get("modified_z_threshold", MODIFIED_Z_THRESHOLD))
        upper = stats.get("mz_upper")
        lower = stats.get("mz_lower")
        if mz > mz_thr:
            return (
                "UPPER",
                f"Yes — above Modified-Z fence ({upper:.3f})",
                f"mz={mz:.2f}",
            )
        if mz < -mz_thr:
            return (
                "LOWER",
                f"Yes — below Modified-Z fence ({lower:.3f})",
                f"mz={mz:.2f}",
            )

    if "IQR" in flagged:
        upper = stats.get("iqr_upper")
        lower = stats.get("iqr_lower")
        if val > upper:
            return "UPPER", f"Yes — above IQR upper fence ({upper:.3f})", "IQR"
        if val < lower:
            return "LOWER", f"Yes — below IQR lower fence ({lower:.3f})", "IQR"

    if "Rate-of-Change" in flagged and not level_hit:
        thr = stats.get("rate_of_change_threshold", float("nan"))
        thr_s = f"{thr:.4g}" if thr == thr else "?"
        return "JUMP", f"Yes — |Δy| above {RATE_OF_CHANGE_PERCENTILE:g}th pct ({thr_s})", "jump"

    if val > float(stats.get("mean", 0)):
        return "UPPER", "Yes — above series mean", flagged[0]
    return "LOWER", "Yes — below series mean", flagged[0]


def build_event_rows(
    times,
    values: np.ndarray,
    result: Dict,
    methods: Optional[List[str]] = None,
    value_label: str = "Value",
) -> List[Dict]:
    """Tabular rows for points flagged by the selected methods (with UPPER/LOWER badges)."""
    masks = result["masks"]
    z_scores = np.asarray(result["z_scores"], dtype=float)
    modified_z = np.asarray(result.get("modified_z", np.zeros(len(values))), dtype=float)
    stats = result["stats"]
    y = np.asarray(values, dtype=float)
    methods = methods or list(CORE_METHODS)
    combined = np.zeros(len(y), dtype=bool)
    for m in methods:
        if m in masks:
            combined |= masks[m]

    rows = []
    for idx in np.where(combined)[0]:
        flagged = [m for m in methods if m in masks and masks[m][idx]]
        if not flagged:
            continue
        val = float(y[idx])
        side, badge, score = _side_and_badge(
            val, flagged, stats, z_scores, modified_z, int(idx)
        )

        ts = times[idx]
        if hasattr(ts, "strftime"):
            date_str = ts.strftime("%Y-%m-%d %H:%M")
        else:
            date_str = str(pd.to_datetime(ts).strftime("%Y-%m-%d %H:%M"))

        # Stable id for checklist / plot pick
        point_id = f"{idx}|{date_str}|{val:.6g}"

        rows.append(
            {
                "id": point_id,
                "index": int(idx),
                "Date": date_str,
                value_label: f"{val:.3f}",
                "Value": float(val),
                "Side": side,
                "Badge": badge,
                "Primary score": score,
                "Detected by": ", ".join(flagged),
                "Method count": len(flagged),
                "Interpretation": badge,
            }
        )
    return rows
