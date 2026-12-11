"""
Build predictive ensembles from point forecasts and residual samples.
"""

from __future__ import annotations

import numpy as np


def residual_ensemble(
    point_forecast,
    resid_matrix: np.ndarray,
) -> np.ndarray:
    """
    Form an ensemble by adding historical residuals to a point forecast.

    Parameters
    ----------
    point_forecast : array-like, shape (horizon,)
        Point predictions for each lead time.
    resid_matrix : ndarray, shape (n_folds, horizon)
        Observation − prediction residuals from earlier rolling-origin folds.
        Only prior folds must be supplied (no future-data leakage).

    Returns
    -------
    ndarray, shape (n_members, horizon)
        Ensemble members. Rows with all-NaN residuals are dropped.
        Empty input → shape (0, horizon).
    """
    yp = np.asarray(point_forecast, dtype=float).reshape(-1)
    horizon = yp.size
    resid = np.asarray(resid_matrix, dtype=float)
    if resid.size == 0:
        return np.empty((0, horizon), dtype=float)
    if resid.ndim == 1:
        resid = resid.reshape(1, -1)

    # Align columns to horizon
    if resid.shape[1] < horizon:
        pad = np.full((resid.shape[0], horizon - resid.shape[1]), np.nan)
        resid = np.hstack([resid, pad])
    elif resid.shape[1] > horizon:
        resid = resid[:, :horizon]

    # Drop rows that are entirely non-finite
    keep = np.any(np.isfinite(resid), axis=1)
    resid = resid[keep]
    if resid.shape[0] == 0:
        return np.empty((0, horizon), dtype=float)

    return resid + yp.reshape(1, -1)


def ensemble_sigma(resid_matrix: np.ndarray, horizon: int) -> np.ndarray:
    """
    Per-lead residual standard deviation for a Gaussian CRPS fallback.

    Leads with < 2 finite residuals → NaN.
    """
    resid = np.asarray(resid_matrix, dtype=float)
    sigma = np.full(horizon, np.nan, dtype=float)
    if resid.size == 0:
        return sigma
    if resid.ndim == 1:
        resid = resid.reshape(1, -1)
    for k in range(min(horizon, resid.shape[1])):
        col = resid[:, k]
        col = col[np.isfinite(col)]
        if col.size >= 2:
            s = float(np.std(col, ddof=1))
            if s > 0:
                sigma[k] = s
    return sigma
