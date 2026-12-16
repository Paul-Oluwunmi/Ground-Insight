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


def nse(y_true, y_pred, reference_mean=None) -> float:
    """
    Nash–Sutcliffe Efficiency.

    ``reference_mean`` is the average of the readings known when the forecast was
    issued (the training data), as in the groundwater-forecast study of Wunsch et
    al. (2021, HESS). If not given, the mean of ``y_true`` is used.
    """
    yt, yp = _masked(y_true, y_pred)
    if len(yt) < 2:
        return float("nan")
    ref = float(yt.mean()) if reference_mean is None else float(reference_mean)
    denom = np.sum((yt - ref) ** 2)
    if denom <= 0:
        return float("nan")
    return float(1.0 - np.sum((yp - yt) ** 2) / denom)


def kge(y_true, y_pred) -> float:
    """
    Kling–Gupta Efficiency.

    Uses moment estimators.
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


def persistence_index(y_true, y_pred, y_baseline) -> float:
    """
    Persistence Index: 1 - SSE(model) / SSE(persistence).

    ``y_baseline`` is the Persistence forecast (last measured level held forward).
    1 = perfect, 0 = no better than persistence, below 0 = worse.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.asarray(y_baseline, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(yb)
    if mask.sum() < 1:
        return float("nan")
    sse_base = float(np.sum((yt[mask] - yb[mask]) ** 2))
    if sse_base <= 0:
        return float("nan")
    return float(1.0 - np.sum((yt[mask] - yp[mask]) ** 2) / sse_base)


def evaluate_forecast(
    y_true, y_pred, y_baseline=None, reference_mean=None
) -> Dict[str, float]:
    """
    Return MAE, RMSE, bias, NSE, KGE and (given a baseline) the Persistence Index.

    ``reference_mean`` is the training-data average used by NSE.
    """
    pi = (
        persistence_index(y_true, y_pred, y_baseline)
        if y_baseline is not None
        else float("nan")
    )
    yt, yp = _masked(y_true, y_pred)
    return {
        "MAE": mae(yt, yp),
        "RMSE": rmse(yt, yp),
        "Bias": mean_bias(yt, yp),
        "NSE": nse(yt, yp, reference_mean),
        "KGE": kge(yt, yp),
        "PI": pi,
        "n": int(len(yt)),
    }
