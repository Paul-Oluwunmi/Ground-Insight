"""
Continuous Ranked Probability Score (CRPS).

Supports:
- Gaussian predictive distributions (closed form)
- Finite ensembles (standard and fair CRPS)
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _as_1d(y) -> np.ndarray:
    return np.asarray(y, dtype=float).reshape(-1)


def crps_gaussian(y, mu, sigma) -> np.ndarray:
    """
    CRPS for N(mu, sigma^2) forecasts.

    CRPS = σ [ z (2 Φ(z) − 1) + 2 φ(z) − 1/√π ]
    where z = (y − μ) / σ.

    Returns NaN where sigma ≤ 0 or inputs are non-finite.
    """
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    # Broadcast to common shape
    y, mu, sigma = np.broadcast_arrays(y, mu, sigma)
    out = np.full(y.shape, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sigma) & (sigma > 0)
    if not np.any(ok):
        return out.reshape(y.shape) if y.ndim else float("nan")

    z = (y[ok] - mu[ok]) / sigma[ok]
    # φ(z) and Φ(z) without scipy
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    # Abraramowitz & Stegun erf approximation → Φ
    Phi = 0.5 * (1.0 + _erf_approx(z / np.sqrt(2.0)))
    out[ok] = sigma[ok] * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    if out.ndim == 0:
        return float(out)
    return out


def _erf_approx(x: np.ndarray) -> np.ndarray:
    """Numerical erf accurate to ~1e-7 (Abramowitz & Stegun 7.1.26)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    a1, a2, a3, a4, a5 = (
        0.254829592,
        -0.284496736,
        1.421413741,
        -1.453152027,
        1.061405429,
    )
    poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def crps_ensemble(
    y,
    ensemble: np.ndarray,
    *,
    fair: bool = True,
) -> np.ndarray:
    """
    Ensemble CRPS for one or more verification times.

    Parameters
    ----------
    y : array-like
        Observations, shape (n,) or scalar.
    ensemble : ndarray
        Members as shape (n_members,) for a single time, or
        (n_members, n_times) for a series.
    fair : bool
        If True, use the fair CRPS (unbiased under exchangeability):
        (1/M) Σ|x_m − y| − 1/(2 M (M−1)) Σᵢⱼ |x_i − x_j|
        Else the standard energy form with 1/(2 M²).

    Returns
    -------
    ndarray or float
        CRPS per time (lower is better). NaN if too few finite members.
    """
    ens = np.asarray(ensemble, dtype=float)
    y_arr = _as_1d(y)

    if ens.ndim == 1:
        ens = ens.reshape(-1, 1)
        if y_arr.size == 1:
            pass
        elif y_arr.size == ens.shape[0]:
            # Ambiguous: treat y as single obs if ens is (M,) already handled;
            # if y matches M, user meant one time — use first y only if size mismatch
            y_arr = np.array([float(np.nanmean(y_arr))])
        else:
            y_arr = y_arr.reshape(-1)
    if ens.ndim != 2:
        raise ValueError("ensemble must be 1-D (members) or 2-D (members, times)")

    n_members, n_times = ens.shape
    if y_arr.size == 1 and n_times > 1:
        y_arr = np.full(n_times, float(y_arr[0]))
    if y_arr.size != n_times:
        raise ValueError(
            f"y length ({y_arr.size}) must match ensemble times ({n_times})"
        )

    out = np.full(n_times, np.nan, dtype=float)
    for t in range(n_times):
        members = ens[:, t]
        yt = y_arr[t]
        finite = np.isfinite(members)
        m = members[finite]
        if (not np.isfinite(yt)) or m.size < 2:
            continue
        M = m.size
        term1 = float(np.mean(np.abs(m - yt)))
        # Pairwise absolute differences
        diffs = np.abs(m[:, None] - m[None, :])
        if fair:
            if M < 2:
                continue
            term2 = float(np.sum(diffs)) / (2.0 * M * (M - 1))
        else:
            term2 = float(np.mean(diffs)) / 2.0
        out[t] = term1 - term2

    if out.size == 1:
        return float(out[0])
    return out


def mean_crps_ensemble(
    y,
    ensemble: np.ndarray,
    *,
    fair: bool = True,
) -> dict:
    """Mean CRPS over finite times; returns score and sample count."""
    scores = crps_ensemble(y, ensemble, fair=fair)
    scores = np.atleast_1d(np.asarray(scores, dtype=float))
    ok = np.isfinite(scores)
    if not np.any(ok):
        return {"CRPS": float("nan"), "n": 0, "fair": fair}
    return {
        "CRPS": float(np.mean(scores[ok])),
        "n": int(ok.sum()),
        "fair": fair,
        "per_lead": scores,
    }
