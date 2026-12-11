"""
Forecast verification metrics.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _masked(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def mae(y_true, y_pred) -> float:
    yt, yp = _masked(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true, y_pred) -> float:
    yt, yp = _masked(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mean_bias(y_true, y_pred) -> float:
    yt, yp = _masked(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(yp - yt))


def nse(y_true, y_pred) -> float:
    """Nash–Sutcliffe Efficiency."""
    yt, yp = _masked(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")
    denom = np.sum((yt - yt.mean()) ** 2)
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((yp - yt) ** 2) / denom)


def kge(y_true, y_pred) -> float:
    """
    Kling–Gupta Efficiency.

    Uses moment estimators only (no LAPACK) for environment robustness.
    """
    yt, yp = _masked(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")

    yt_m = float(yt.mean())
    yp_m = float(yp.mean())
    yt_var = float(np.mean((yt - yt_m) ** 2))
    yp_var = float(np.mean((yp - yp_m) ** 2))
    if yt_var <= 0 or yp_var <= 0:
        return float("nan")

    yt_s = float(np.sqrt(yt_var))
    yp_s = float(np.sqrt(yp_var))
    denom = float(np.sqrt(np.sum((yt - yt_m) ** 2) * np.sum((yp - yp_m) ** 2)))
    if denom <= 0:
        return float("nan")
    r = float(np.sum((yt - yt_m) * (yp - yp_m)) / denom)
    alpha = yp_s / yt_s
    beta = yp_m / yt_m if yt_m != 0 else float("nan")
    if not np.isfinite(beta):
        return float("nan")
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def evaluate_forecast(y_true, y_pred) -> Dict[str, float]:
    """Return MAE, RMSE, bias, NSE and KGE."""
    yt, yp = _masked(y_true, y_pred)
    return {
        "MAE": mae(yt, yp),
        "RMSE": rmse(yt, yp),
        "Bias": mean_bias(yt, yp),
        "NSE": nse(yt, yp),
        "KGE": kge(yt, yp),
        "n": int(len(yt)),
    }
