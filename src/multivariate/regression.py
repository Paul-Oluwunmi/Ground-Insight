"""
Ordinary least-squares multiple regression (LAPACK-free).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats

from .linalg_safe import gauss_jordan_inverse, matmul, ols_normal_equations


def ols_regression(
    matrix: np.ndarray,
    columns: Sequence[str],
    target: str,
    *,
    add_intercept: bool = True,
) -> Dict:
    """
    Regress ``target`` on the remaining columns.

    Returns coefficients, R², adj-R², RMSE, residual diagnostics summary.
    Safe on singular designs (returns ok=False).
    """
    names = list(columns)
    if target not in names:
        return {"ok": False, "message": f"Target '{target}' not in columns."}

    X_full = np.asarray(matrix, dtype=float)
    t_idx = names.index(target)
    y = X_full[:, t_idx]
    pred_names = [n for i, n in enumerate(names) if i != t_idx]
    if not pred_names:
        return {"ok": False, "message": "Need at least one predictor column."}

    X = np.column_stack(
        [X_full[:, i] for i, n in enumerate(names) if n != target]
    )
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y = y[mask]
    X = X[mask]
    n = int(y.size)
    k = int(X.shape[1])
    if n < k + 2:
        return {
            "ok": False,
            "message": f"Need n ≥ k+2 observations (n={n}, k={k}).",
        }

    if add_intercept:
        X_design = np.column_stack([np.ones(n), X])
        coef_names = ["intercept"] + pred_names
    else:
        X_design = X
        coef_names = list(pred_names)

    try:
        beta = ols_normal_equations(X_design, y)
    except Exception as exc:
        return {"ok": False, "message": f"OLS failed: {exc}"}

    y_hat = matmul(X_design, beta)
    resid = y - y_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        return {"ok": False, "message": "Target is constant; R² undefined."}

    r2 = 1.0 - ss_res / ss_tot
    p_params = X_design.shape[1]
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - p_params, 1)
    rmse = float(np.sqrt(ss_res / max(n - p_params, 1)))

    coef_se = np.full(p_params, np.nan)
    coef_t = np.full(p_params, np.nan)
    coef_p = np.full(p_params, np.nan)
    try:
        xtx_inv = gauss_jordan_inverse(matmul(X_design.T, X_design))
        sigma2 = ss_res / max(n - p_params, 1)
        se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
        coef_se = se
        with np.errstate(divide="ignore", invalid="ignore"):
            coef_t = beta / se
        df = n - p_params
        # Avoid scipy.stats.t if it pulls LAPACK; use normal approx for large df
        if df > 30:
            from math import erfc, sqrt

            coef_p = np.array(
                [
                    float(erfc(abs(tt) / sqrt(2.0))) if np.isfinite(tt) else float("nan")
                    for tt in coef_t
                ]
            )
        else:
            coef_p = np.array(
                [
                    float(2 * stats.t.sf(abs(tt), df)) if np.isfinite(tt) else float("nan")
                    for tt in coef_t
                ]
            )
    except Exception:
        pass

    return {
        "ok": True,
        "message": "",
        "target": target,
        "predictors": pred_names,
        "coef_names": coef_names,
        "coefficients": np.asarray(beta, dtype=float),
        "std_errors": coef_se.astype(float),
        "t_stats": coef_t.astype(float),
        "p_values": coef_p.astype(float),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "rmse": rmse,
        "n": n,
        "k": k,
        "residuals": resid,
        "fitted": y_hat,
        "y": y,
    }
