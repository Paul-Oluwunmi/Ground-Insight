"""
Pearson, Spearman and partial correlation matrices.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import stats


def correlation_matrix(
    matrix: np.ndarray,
    columns,
    *,
    method: str = "pearson",
) -> Dict:
    """
    Pairwise correlation matrix with p-values (two-sided).

    method: 'pearson' or 'spearman'
    Incomplete pairs within a column pair are skipped (pairwise).
    For a pre-aligned complete-case matrix, pairwise == listwise.
    """
    X = np.asarray(matrix, dtype=float)
    names = list(columns)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("matrix shape must be (n, p) matching columns")
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")

    p = X.shape[1]
    corr = np.eye(p, dtype=float)
    pvals = np.zeros((p, p), dtype=float)
    counts = np.zeros((p, p), dtype=int)

    for i in range(p):
        for j in range(i + 1, p):
            xi, xj = X[:, i], X[:, j]
            mask = np.isfinite(xi) & np.isfinite(xj)
            n = int(mask.sum())
            counts[i, j] = counts[j, i] = n
            if n < 3:
                corr[i, j] = corr[j, i] = float("nan")
                pvals[i, j] = pvals[j, i] = float("nan")
                continue
            a, b = xi[mask], xj[mask]
            # Constant pair → undefined
            if np.std(a) == 0 or np.std(b) == 0:
                corr[i, j] = corr[j, i] = float("nan")
                pvals[i, j] = pvals[j, i] = float("nan")
                continue
            if method == "pearson":
                r, pv = stats.pearsonr(a, b)
            else:
                r, pv = stats.spearmanr(a, b)
            corr[i, j] = corr[j, i] = float(r)
            pvals[i, j] = pvals[j, i] = float(pv)

    np.fill_diagonal(counts, X.shape[0])
    return {
        "method": method,
        "columns": names,
        "correlation": corr,
        "p_values": pvals,
        "n_pairs": counts,
    }


def partial_correlation_matrix(matrix: np.ndarray, columns) -> Dict:
    """
    Partial correlations via the precision (inverse covariance) matrix.

    ρ_ij|rest = −P_ij / sqrt(P_ii P_jj)

    Returns NaNs if the covariance is singular or n ≤ p.
    """
    X = np.asarray(matrix, dtype=float)
    names = list(columns)
    n, p = X.shape
    out_corr = np.full((p, p), np.nan, dtype=float)
    np.fill_diagonal(out_corr, 1.0)

    if n <= p + 1:
        return {
            "method": "partial",
            "columns": names,
            "correlation": out_corr,
            "p_values": np.full((p, p), np.nan),
            "n_pairs": np.full((p, p), n, dtype=int),
            "ok": False,
            "message": f"Need n > p+1 for partial correlation (n={n}, p={p}).",
        }

    # Standardise for numerical stability
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    if not np.all(np.isfinite(sd)):
        return {
            "method": "partial",
            "columns": names,
            "correlation": out_corr,
            "p_values": np.full((p, p), np.nan),
            "n_pairs": np.full((p, p), n, dtype=int),
            "ok": False,
            "message": "Constant column present; cannot invert covariance.",
        }

    Z = (X - mu) / sd
    from .linalg_safe import gauss_jordan_inverse, matmul

    cov = matmul(Z.T, Z) / max(n - 1, 1)
    try:
        prec = gauss_jordan_inverse(cov)
    except Exception:
        return {
            "method": "partial",
            "columns": names,
            "correlation": out_corr,
            "p_values": np.full((p, p), np.nan),
            "n_pairs": np.full((p, p), n, dtype=int),
            "ok": False,
            "message": "Covariance matrix is singular.",
        }

    for i in range(p):
        for j in range(i + 1, p):
            denom = prec[i, i] * prec[j, j]
            if denom <= 0 or not np.isfinite(denom):
                r = float("nan")
            else:
                r = float(-prec[i, j] / np.sqrt(denom))
                r = float(np.clip(r, -1.0, 1.0))
            out_corr[i, j] = out_corr[j, i] = r

    # Approximate p-values via Fisher z with df = n − p − 2? use n-k-2 with k=p-2
    df = n - p
    pvals = np.zeros((p, p), dtype=float)
    for i in range(p):
        for j in range(i + 1, p):
            r = out_corr[i, j]
            if not np.isfinite(r) or abs(r) >= 1 or df <= 0:
                pv = float("nan")
            else:
                z = 0.5 * np.log((1 + r) / (1 - r))
                se = 1.0 / np.sqrt(df)
                pv = float(2 * stats.norm.sf(abs(z) / se))
            pvals[i, j] = pvals[j, i] = pv

    return {
        "method": "partial",
        "columns": names,
        "correlation": out_corr,
        "p_values": pvals,
        "n_pairs": np.full((p, p), n, dtype=int),
        "ok": True,
        "message": "",
    }
