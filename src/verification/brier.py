"""
Brier score for binary threshold events (e.g. level below a drought threshold).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def event_outcomes(y, threshold: float, *, below: bool = True) -> np.ndarray:
    """
    Binary outcomes: 1 if the event occurs, 0 otherwise.

    below=True → event is y < threshold (drought / low-level).
    Non-finite y → NaN outcome (excluded from scores).
    """
    y = np.asarray(y, dtype=float)
    out = np.full(y.shape, np.nan, dtype=float)
    ok = np.isfinite(y) & np.isfinite(threshold)
    if below:
        out[ok] = (y[ok] < threshold).astype(float)
    else:
        out[ok] = (y[ok] > threshold).astype(float)
    return out


def event_probabilities_ensemble(
    ensemble: np.ndarray,
    threshold: float,
    *,
    below: bool = True,
) -> np.ndarray:
    """
    Event probability = fraction of finite ensemble members satisfying the event.

    ensemble : (n_members,) or (n_members, n_times)
    """
    ens = np.asarray(ensemble, dtype=float)
    if ens.ndim == 1:
        ens = ens.reshape(-1, 1)
    if ens.ndim != 2:
        raise ValueError("ensemble must be 1-D or 2-D (members, times)")

    n_times = ens.shape[1]
    probs = np.full(n_times, np.nan, dtype=float)
    for t in range(n_times):
        m = ens[:, t]
        m = m[np.isfinite(m)]
        if m.size == 0 or not np.isfinite(threshold):
            continue
        if below:
            probs[t] = float(np.mean(m < threshold))
        else:
            probs[t] = float(np.mean(m > threshold))
    if probs.size == 1:
        return float(probs[0])
    return probs


def brier_score(
    probabilities,
    outcomes,
) -> dict:
    """
    Brier score BS = mean( (p − o)² ) over finite pairs.

    Perfect = 0; worst = 1 for binary events.
    """
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    o = np.asarray(outcomes, dtype=float).reshape(-1)
    if p.size != o.size:
        raise ValueError("probabilities and outcomes must have the same length")
    mask = np.isfinite(p) & np.isfinite(o)
    if mask.sum() == 0:
        return {"Brier": float("nan"), "n": 0}
    # Clamp probabilities into [0, 1] for numerical safety
    pc = np.clip(p[mask], 0.0, 1.0)
    oc = o[mask]
    bs = float(np.mean((pc - oc) ** 2))
    return {"Brier": bs, "n": int(mask.sum())}
