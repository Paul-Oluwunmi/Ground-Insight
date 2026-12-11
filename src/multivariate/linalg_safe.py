"""
Small-matrix linear algebra without BLAS/LAPACK (environment-safe).

Some Windows conda setups crash inside 2-D ``numpy`` matmul / ``linalg``
DLL entry points. Ground-Insight multivariate problems are low-dimensional
(typically p ≤ 20), so dense pure-Python loops over 1-D ``np.dot`` are fine.
"""

from __future__ import annotations

import numpy as np


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product A @ B using only 1-D dots (avoids broken BLAS gemm)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 1 and b.ndim == 1:
        return np.array(np.dot(a, b), dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, -1)
        out = matmul(a, b)
        return out.reshape(-1)
    if b.ndim == 1:
        b = b.reshape(-1, 1)
        out = matmul(a, b)
        return out.reshape(-1)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul supports 1-D/2-D arrays only")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"shape mismatch: {a.shape} @ {b.shape}")
    m, k = a.shape
    n = b.shape[1]
    out = np.empty((m, n), dtype=float)
    bt = b.T  # views OK
    for i in range(m):
        ai = a[i]
        for j in range(n):
            out[i, j] = float(np.dot(ai, bt[j]))
    return out


def gauss_jordan_inverse(a: np.ndarray) -> np.ndarray:
    """Invert a square matrix by Gauss–Jordan elimination with partial pivoting."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Matrix must be square")
    n = a.shape[0]
    m = np.concatenate([a.copy(), np.eye(n)], axis=1)
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(m[col:, col])))
        if abs(m[pivot, col]) < 1e-15:
            raise np.linalg.LinAlgError("Singular matrix")
        if pivot != col:
            m[[col, pivot]] = m[[pivot, col]]
        m[col] = m[col] / m[col, col]
        for row in range(n):
            if row == col:
                continue
            m[row] = m[row] - m[row, col] * m[col]
    return m[:, n:]


def solve_linear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A x = b via inverse (small systems)."""
    return matmul(gauss_jordan_inverse(a), np.asarray(b, dtype=float))


def ols_normal_equations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """β = (X'X)^{-1} X'y using BLAS-free matmul."""
    Xt = np.asarray(X, dtype=float).T
    XtX = matmul(Xt, X)
    Xty = matmul(Xt, np.asarray(y, dtype=float))
    return solve_linear(XtX, Xty)


def symmetric_eigen_jacobi(
    a: np.ndarray,
    *,
    tol: float = 1e-10,
    max_sweeps: int = 100,
) -> tuple:
    """
    Jacobi eigenvalue decomposition for a real symmetric matrix.

    Returns eigenvalues (descending) and eigenvectors as columns.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Matrix must be square")
    n = a.shape[0]
    a = 0.5 * (a + a.T)
    v = np.eye(n, dtype=float)
    for _ in range(max_sweeps):
        off = np.abs(a.copy())
        np.fill_diagonal(off, 0.0)
        idx = int(np.argmax(off))
        i, j = divmod(idx, n)
        if abs(a[i, j]) < tol:
            break
        theta = 0.5 * np.arctan2(2.0 * a[i, j], (a[i, i] - a[j, j]))
        c = np.cos(theta)
        s = np.sin(theta)
        aii, ajj, aij = a[i, i], a[j, j], a[i, j]
        a[i, i] = c * c * aii - 2 * s * c * aij + s * s * ajj
        a[j, j] = s * s * aii + 2 * s * c * aij + c * c * ajj
        a[i, j] = a[j, i] = 0.0
        for k in range(n):
            if k == i or k == j:
                continue
            aik, ajk = a[i, k], a[j, k]
            a[i, k] = a[k, i] = c * aik - s * ajk
            a[j, k] = a[k, j] = s * aik + c * ajk
        for k in range(n):
            vik, vjk = v[k, i], v[k, j]
            v[k, i] = c * vik - s * vjk
            v[k, j] = s * vik + c * vjk

    eigvals = np.diag(a).copy()
    order = np.argsort(eigvals)[::-1]
    return eigvals[order], v[:, order]
