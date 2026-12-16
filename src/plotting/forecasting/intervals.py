"""
Lead-time prediction intervals and empirical coverage checks.

Intervals are built from rolling-origin residuals stratified by lead time
(day 1, day 2, …), not from a single constant band around the forecast.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .constants import (
    INTERVAL_LOWER_Q,
    INTERVAL_MIN_RESIDUALS,
    INTERVAL_UPPER_Q,
    ROLLING_MIN_HISTORY_BEFORE_ORIGIN,
)
from .data_prep import (
    lead_forecast,
    lead_observed,
    prepare_daily_series,
    time_holdout_split,
)
from .registry import MODEL_FUNCS
from .settings import ForecastSettings, resolve


def collect_lead_residuals(
    data,
    well: str,
    model_name: str,
    horizon: int,
    n_origins: Optional[int] = None,
    step: Optional[int] = None,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Collect (obs − pred) residuals for each lead time across rolling origins.

    Returns
    -------
    resid : ndarray, shape (n_folds, horizon)
        NaN where a fold could not produce a prediction.
    origins : list of origin date strings (one per fold row)
    """
    if model_name not in MODEL_FUNCS:
        raise ValueError(f"Unknown model '{model_name}'")

    s = resolve(settings)
    n_origins = s.n_origins if n_origins is None else n_origins
    step = step if step is not None else s.step_for(horizon)
    daily = prepare_daily_series(data, well, s.rainfall_column)
    min_needed = horizon + step * n_origins + ROLLING_MIN_HISTORY_BEFORE_ORIGIN
    if len(daily) < min_needed:
        # Fall back to fewer origins rather than failing interval construction.
        n_origins = max(
            2,
            (len(daily) - horizon - ROLLING_MIN_HISTORY_BEFORE_ORIGIN) // max(step, 1),
        )

    rows: List[np.ndarray] = []
    origins: List[str] = []
    for i in range(n_origins):
        end = len(daily) - i * step
        if end - horizon <= ROLLING_MIN_HISTORY_BEFORE_ORIGIN:
            break
        subset = daily.iloc[:end]
        try:
            train, test = time_holdout_split(subset, horizon)
            pred = MODEL_FUNCS[model_name](
                train, horizon, use_rainfall=use_rainfall, settings=s
            )
            # Entry k is lead k+1 calendar days after the origin; NaN if that
            # day was not observed, so gaps never shift residuals to the wrong lead.
            resid = lead_observed(train, test, horizon) - lead_forecast(
                train, pred, horizon
            )
            rows.append(resid)
            origins.append(str(train.index[-1].date()))
        except Exception:
            continue

    if len(rows) < 2:
        return np.empty((0, horizon)), []
    return np.vstack(rows), origins


def lead_time_intervals(
    resid_matrix: np.ndarray,
    forward: pd.Series,
    lower_q: float = INTERVAL_LOWER_Q,
    upper_q: float = INTERVAL_UPPER_Q,
) -> Tuple[pd.Series, pd.Series, Dict]:
    """
    Build lower/upper bands for a forward forecast using per-lead residual quantiles.

    residual = observation − prediction
    band_lead_k = forward[k] + quantile_k(residual)

    When a lead has fewer than INTERVAL_MIN_RESIDUALS finite residuals, that
    lead falls back to the pooled residual quantiles across all leads.
    """
    horizon = len(forward)
    if resid_matrix.size == 0 or resid_matrix.shape[0] < 1:
        nan_s = pd.Series(np.nan, index=forward.index)
        return nan_s.rename("lower"), nan_s.rename("upper"), {"ok": False, "n_folds": 0}

    pooled = resid_matrix[np.isfinite(resid_matrix)]
    if pooled.size < INTERVAL_MIN_RESIDUALS:
        nan_s = pd.Series(np.nan, index=forward.index)
        return nan_s.rename("lower"), nan_s.rename("upper"), {
            "ok": False,
            "n_folds": int(resid_matrix.shape[0]),
        }

    pooled_lo = float(np.quantile(pooled, lower_q))
    pooled_hi = float(np.quantile(pooled, upper_q))

    lower_vals = []
    upper_vals = []
    n_per_lead = []
    for k in range(horizon):
        col = resid_matrix[:, k] if k < resid_matrix.shape[1] else np.array([])
        col = col[np.isfinite(col)]
        n_per_lead.append(int(col.size))
        if col.size >= INTERVAL_MIN_RESIDUALS:
            lo = float(np.quantile(col, lower_q))
            hi = float(np.quantile(col, upper_q))
        else:
            lo, hi = pooled_lo, pooled_hi
        lower_vals.append(float(forward.iloc[k]) + lo)
        upper_vals.append(float(forward.iloc[k]) + hi)

    meta = {
        "ok": True,
        "n_folds": int(resid_matrix.shape[0]),
        "n_per_lead": n_per_lead,
        "lower_q": lower_q,
        "upper_q": upper_q,
        "method": "lead_time_residual_quantiles",
        "nominal_coverage": float(upper_q - lower_q),
    }
    lower = pd.Series(lower_vals, index=forward.index, name="lower")
    upper = pd.Series(upper_vals, index=forward.index, name="upper")
    return lower, upper, meta


def empirical_coverage(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_offsets: np.ndarray,
    upper_offsets: np.ndarray,
    nominal: float = INTERVAL_UPPER_Q - INTERVAL_LOWER_Q,
) -> Dict[str, float]:
    """
    Fraction of hold-out observations falling inside pred + residual offsets.

    lower_offsets / upper_offsets are the residual quantiles (not absolute levels).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = yp + np.asarray(lower_offsets, dtype=float)
    hi = yp + np.asarray(upper_offsets, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lo) & np.isfinite(hi)
    if mask.sum() == 0:
        return {"coverage": float("nan"), "n": 0, "nominal": float("nan")}
    inside = (yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])
    return {
        "coverage": float(inside.mean()),
        "n": int(mask.sum()),
        "nominal": float(nominal),
    }


def residual_offsets_from_matrix(
    resid_matrix: np.ndarray,
    horizon: int,
    lower_q: float = INTERVAL_LOWER_Q,
    upper_q: float = INTERVAL_UPPER_Q,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-lead residual quantile offsets (add to predictions)."""
    pooled = resid_matrix[np.isfinite(resid_matrix)]
    if pooled.size < INTERVAL_MIN_RESIDUALS:
        return np.full(horizon, np.nan), np.full(horizon, np.nan)
    pooled_lo = float(np.quantile(pooled, lower_q))
    pooled_hi = float(np.quantile(pooled, upper_q))
    lo = np.empty(horizon)
    hi = np.empty(horizon)
    for k in range(horizon):
        col = resid_matrix[:, k] if k < resid_matrix.shape[1] else np.array([])
        col = col[np.isfinite(col)]
        if col.size >= INTERVAL_MIN_RESIDUALS:
            lo[k] = float(np.quantile(col, lower_q))
            hi[k] = float(np.quantile(col, upper_q))
        else:
            lo[k] = pooled_lo
            hi[k] = pooled_hi
    return lo, hi
