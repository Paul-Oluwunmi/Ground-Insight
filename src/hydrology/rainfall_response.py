"""
Rainfall–groundwater response analysis on the canonical Ground-Insight schema.

Uses daily-aligned rainfall (``mm_Rain``) and a groundwater level column.
Reports cross-correlation by lag, peak lag, and a simple cumulative-rainfall
association. Statistical association only — not a physical recharge proof.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _to_pandas(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    try:
        import polars as pl

        if isinstance(data, pl.DataFrame):
            return data.to_pandas()
    except Exception:
        pass
    from src.data_loading.utils import polars_to_pandas

    return polars_to_pandas(data)


def _daily_pair(
    data,
    well: str,
    rainfall_column: str = "mm_Rain",
) -> pd.DataFrame:
    df = _to_pandas(data)
    if "DateTime" not in df.columns:
        raise ValueError("Data must include DateTime")
    if well not in df.columns:
        raise ValueError(f"Well '{well}' not found")
    if rainfall_column not in df.columns:
        raise ValueError(
            f"Rainfall column '{rainfall_column}' not found. "
            "Load rainfall or publish an Env Data extract as mm_Rain."
        )

    work = df[["DateTime", well, rainfall_column]].copy()
    work["DateTime"] = pd.to_datetime(work["DateTime"], errors="coerce")
    work = work.dropna(subset=["DateTime"]).sort_values("DateTime")
    work[well] = pd.to_numeric(work[well], errors="coerce")
    work[rainfall_column] = pd.to_numeric(work[rainfall_column], errors="coerce")
    daily = (
        work.set_index("DateTime")
        .resample("D")
        .agg({well: "mean", rainfall_column: "sum"})
        .rename(columns={well: "level", rainfall_column: "rain"})
    )
    # Keep rows where level is present; rain missing → 0 for that day
    daily["rain"] = daily["rain"].fillna(0.0)
    daily = daily.dropna(subset=["level"])
    return daily


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    a, b = a[mask], b[mask]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def cross_correlation_by_lag(
    rain: np.ndarray,
    level: np.ndarray,
    *,
    max_lag_days: int = 60,
) -> Dict:
    """
    Correlation between rain_t and level_{t+lag} for lag = 0..max_lag_days.

    Positive lag = groundwater responds after rainfall (usual recharge direction).
    """
    rain = np.asarray(rain, dtype=float)
    level = np.asarray(level, dtype=float)
    n = min(len(rain), len(level))
    rain, level = rain[:n], level[:n]
    lags = np.arange(0, int(max_lag_days) + 1)
    corr = np.full(lags.shape, np.nan, dtype=float)
    counts = np.zeros(lags.shape, dtype=int)
    for i, lag in enumerate(lags):
        if lag == 0:
            r = rain
            y = level
        else:
            if n <= lag:
                continue
            r = rain[: n - lag]
            y = level[lag:]
        counts[i] = int(np.sum(np.isfinite(r) & np.isfinite(y)))
        corr[i] = _pearson(r, y)

    finite = np.isfinite(corr)
    if not np.any(finite):
        peak_lag = None
        peak_r = float("nan")
    else:
        # Prefer strongest absolute association among positive correlations first
        pos = finite & (corr > 0)
        if np.any(pos):
            j = int(np.nanargmax(np.where(pos, corr, -np.inf)))
        else:
            j = int(np.nanargmax(np.abs(corr)))
        peak_lag = int(lags[j])
        peak_r = float(corr[j])

    return {
        "lags": lags,
        "correlation": corr,
        "n_pairs": counts,
        "peak_lag": peak_lag,
        "peak_correlation": peak_r,
        "max_lag_days": int(max_lag_days),
    }


def cumulative_rain_correlation(
    rain: np.ndarray,
    level: np.ndarray,
    *,
    windows=(3, 7, 14, 30),
) -> Dict:
    """
    Correlate level with trailing cumulative rainfall over several windows.

    Uses contemporaneous alignment (cum rain ending at t vs level at t).
    """
    rain = pd.Series(np.asarray(rain, dtype=float))
    level = np.asarray(level, dtype=float)
    rows = []
    for w in windows:
        cum = rain.rolling(int(w), min_periods=max(1, int(w) // 2)).sum().to_numpy()
        r = _pearson(cum, level)
        rows.append({"window_days": int(w), "correlation": r})
    best = None
    if rows:
        finite = [row for row in rows if row["correlation"] == row["correlation"]]
        if finite:
            best = max(finite, key=lambda row: abs(row["correlation"]))
    return {"windows": rows, "best": best}


def analyse_rainfall_groundwater_response(
    data,
    well: str,
    *,
    rainfall_column: str = "mm_Rain",
    max_lag_days: int = 60,
    cum_windows=(3, 7, 14, 30),
    min_days: int = 60,
) -> Dict:
    """
    Full response summary for one well against rainfall.
    """
    daily = _daily_pair(data, well, rainfall_column=rainfall_column)
    if len(daily) < min_days:
        return {
            "ok": False,
            "message": (
                f"Need ≥ {min_days} overlapping daily points; got {len(daily)}."
            ),
            "well": well,
        }

    xcorr = cross_correlation_by_lag(
        daily["rain"].values,
        daily["level"].values,
        max_lag_days=max_lag_days,
    )
    cum = cumulative_rain_correlation(
        daily["rain"].values,
        daily["level"].values,
        windows=cum_windows,
    )

    # Wet days: rainfall at/above median of positive rain days
    positive = daily.loc[daily["rain"] > 0, "rain"]
    if len(positive):
        thr = float(positive.median())
        wet_mask = daily["rain"].values >= thr
    else:
        thr = 0.0
        wet_mask = np.zeros(len(daily), dtype=bool)

    return {
        "ok": True,
        "message": "",
        "well": well,
        "rainfall_column": rainfall_column,
        "n_days": int(len(daily)),
        "date_start": str(daily.index[0].date()),
        "date_end": str(daily.index[-1].date()),
        "cross_correlation": xcorr,
        "cumulative": cum,
        "wet_day_threshold_mm": thr,
        "n_wet_days": int(wet_mask.sum()),
        "daily": daily,
        "interpretation_note": (
            "Associations are statistical. Peak lag is the lag with strongest "
            "correlation between rainfall and later groundwater level; it is not "
            "by itself proof of recharge."
        ),
    }
