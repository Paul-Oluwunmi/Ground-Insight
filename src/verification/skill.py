"""
Skill scores and lead-time error aggregation.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def skill_score(
    score_model: float,
    score_baseline: float,
    *,
    greater_is_better: bool = False,
) -> float:
    """
    Generic skill score.

    For error metrics (MAE/RMSE/CRPS/Brier; lower better):
        SS = 1 − score_model / score_baseline
    For accuracy metrics (greater better):
        SS = (score_model − score_baseline) / (perfect − score_baseline)
        with perfect = 1 (NSE/KGE-style); here we use the lower-better form
        unless greater_is_better is set with perfect=1.

    Returns NaN if baseline is non-positive (lower-better) or undefined.
    """
    sm = float(score_model) if score_model == score_model else float("nan")
    sb = float(score_baseline) if score_baseline == score_baseline else float("nan")
    if not (np.isfinite(sm) and np.isfinite(sb)):
        return float("nan")

    if greater_is_better:
        # Perfect = 1.0 reference (NSE/KGE style)
        denom = 1.0 - sb
        if abs(denom) < 1e-15:
            return float("nan")
        return float((sm - sb) / denom)

    if sb <= 0:
        return float("nan")
    return float(1.0 - sm / sb)


def lead_time_rmse(error_matrix: np.ndarray) -> np.ndarray:
    """
    RMSE per lead column from an (n_folds, horizon) residual/error matrix.

    error_matrix may contain NaNs; columns with no finite values → NaN.
    """
    err = np.asarray(error_matrix, dtype=float)
    if err.ndim != 2 or err.size == 0:
        return np.array([], dtype=float)
    horizon = err.shape[1]
    out = np.full(horizon, np.nan, dtype=float)
    for k in range(horizon):
        col = err[:, k]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        out[k] = float(np.sqrt(np.mean(col ** 2)))
    return out


def lead_time_mae(error_matrix: np.ndarray) -> np.ndarray:
    """MAE per lead column from an (n_folds, horizon) error matrix."""
    err = np.asarray(error_matrix, dtype=float)
    if err.ndim != 2 or err.size == 0:
        return np.array([], dtype=float)
    horizon = err.shape[1]
    out = np.full(horizon, np.nan, dtype=float)
    for k in range(horizon):
        col = err[:, k]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        out[k] = float(np.mean(np.abs(col)))
    return out


def lead_skill_table(
    rmse_model: np.ndarray,
    rmse_persistence: np.ndarray,
    rmse_seasonal: np.ndarray,
) -> Dict:
    """
    Build per-lead RMSE and skill vs persistence / seasonal-naive.

    Skill = 1 − RMSE_model / RMSE_baseline (positive ⇒ better than baseline).
    """
    rmse_model = np.asarray(rmse_model, dtype=float).reshape(-1)
    rmse_persistence = np.asarray(rmse_persistence, dtype=float).reshape(-1)
    rmse_seasonal = np.asarray(rmse_seasonal, dtype=float).reshape(-1)
    horizon = int(
        max(rmse_model.size, rmse_persistence.size, rmse_seasonal.size)
    )

    def _pad(a):
        out = np.full(horizon, np.nan)
        n = min(horizon, a.size)
        out[:n] = a[:n]
        return out

    rm = _pad(rmse_model)
    rp = _pad(rmse_persistence)
    rs = _pad(rmse_seasonal)

    skill_p = np.array(
        [skill_score(rm[k], rp[k], greater_is_better=False) for k in range(horizon)]
    )
    skill_s = np.array(
        [skill_score(rm[k], rs[k], greater_is_better=False) for k in range(horizon)]
    )

    return {
        "lead": np.arange(1, horizon + 1),
        "rmse_model": rm,
        "rmse_persistence": rp,
        "rmse_seasonal_naive": rs,
        "skill_vs_persistence": skill_p,
        "skill_vs_seasonal_naive": skill_s,
        "horizon": horizon,
    }
