"""
Principal Component Analysis via eigen-decomposition of the correlation matrix
(LAPACK-free Jacobi solver).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .linalg_safe import matmul, symmetric_eigen_jacobi


def run_pca(
    matrix: np.ndarray,
    columns: Sequence[str],
    *,
    n_components: Optional[int] = None,
) -> Dict:
    """
    Standardise columns (z-score), eigen-decompose the correlation matrix.
    """
    X = np.asarray(matrix, dtype=float)
    names = list(columns)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("matrix shape must match columns")
    n, p = X.shape
    if n < 2 or p < 2:
        return {"ok": False, "message": "Need at least 2 rows and 2 columns for PCA."}

    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    if not np.all(sd > 0):
        return {"ok": False, "message": "Constant column present; cannot standardise."}

    Z = (X - mu) / sd
    # Correlation matrix of standardised data = covariance of Z
    cov = matmul(Z.T, Z) / max(n - 1, 1)
    try:
        eigvals, eigvecs = symmetric_eigen_jacobi(cov)
    except Exception as exc:
        return {"ok": False, "message": f"Eigen-decomposition failed: {exc}"}

    # Numerical floor for tiny negative eigenvalues
    eigvals = np.maximum(eigvals, 0.0)
    total = float(eigvals.sum())
    if not np.isfinite(total) or total <= 0:
        return {"ok": False, "message": "Total variance is zero."}

    max_k = min(p, n - 1, int(np.sum(eigvals > 1e-12)))
    k = max_k if n_components is None else int(min(n_components, max_k))
    if k < 1:
        return {"ok": False, "message": "No principal components available."}

    explained = eigvals[:k] / total
    cumulative = np.cumsum(explained)
    loadings = eigvecs[:, :k]  # p × k
    scores = matmul(Z, loadings)

    return {
        "ok": True,
        "message": "",
        "columns": names,
        "n_components": k,
        "loadings": loadings,
        "scores": scores,
        "eigenvalues": eigvals[:k],
        "explained_variance_ratio": explained,
        "cumulative_variance_ratio": cumulative,
        "mean": mu,
        "std": sd,
        "n": n,
        "p": p,
    }
