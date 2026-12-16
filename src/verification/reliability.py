"""
Reliability diagram data: predicted event probability vs observed frequency.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def reliability_curve(
    probabilities,
    outcomes,
    *,
    n_bins: int = 10,
) -> Dict:
    """
    Bin forecast probabilities and compare to observed event frequency.

    Returns
    -------
    dict with:
      bin_centers, forecast_mean, observed_freq, counts,
      n (total finite pairs), n_bins
    Empty / insufficient data → NaN arrays and counts of zero.
    """
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    o = np.asarray(outcomes, dtype=float).reshape(-1)
    if p.size != o.size:
        raise ValueError("probabilities and outcomes must have the same length")

    mask = np.isfinite(p) & np.isfinite(o)
    n = int(mask.sum())
    empty = {
        "bin_centers": np.full(n_bins, np.nan),
        "forecast_mean": np.full(n_bins, np.nan),
        "observed_freq": np.full(n_bins, np.nan),
        "counts": np.zeros(n_bins, dtype=int),
        "n": n,
        "n_bins": n_bins,
    }
    if n == 0 or n_bins < 1:
        return empty

    pc = np.clip(p[mask], 0.0, 1.0)
    oc = o[mask]

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Put p=1 into the last bin
    idx = np.digitize(pc, edges[1:-1], right=False)
    idx = np.clip(idx, 0, n_bins - 1)

    forecast_mean = np.full(n_bins, np.nan)
    observed_freq = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    centers = 0.5 * (edges[:-1] + edges[1:])

    for b in range(n_bins):
        sel = idx == b
        counts[b] = int(sel.sum())
        if counts[b] == 0:
            continue
        forecast_mean[b] = float(np.mean(pc[sel]))
        observed_freq[b] = float(np.mean(oc[sel]))

    return {
        "bin_centers": centers,
        "forecast_mean": forecast_mean,
        "observed_freq": observed_freq,
        "counts": counts,
        "n": n,
        "n_bins": n_bins,
        "edges": edges,
    }


def reliability_rows(curve: Dict) -> List[Dict]:
    """Flatten reliability curve into exportable row dicts."""
    rows = []
    centers = curve.get("bin_centers", [])
    fmean = curve.get("forecast_mean", [])
    ofreq = curve.get("observed_freq", [])
    counts = curve.get("counts", [])
    for i in range(len(centers)):
        rows.append(
            {
                "bin": i + 1,
                "bin_center": float(centers[i]) if np.isfinite(centers[i]) else None,
                "forecast_mean": float(fmean[i]) if np.isfinite(fmean[i]) else None,
                "observed_freq": float(ofreq[i]) if np.isfinite(ofreq[i]) else None,
                "count": int(counts[i]),
            }
        )
    return rows
