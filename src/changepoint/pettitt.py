"""
Change-point detectors for a 1-D series.

- Pettitt test (non-parametric mean/distribution shift)
- Bootstrap / permutation refinement of Pettitt p-value and change-index CI
- Simple CUSUM mean-shift index (largest |CUSUM| location)

These answer \"did the regime change?\" rather than \"is this point an outlier?\".
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _pettitt_statistic(z: np.ndarray) -> Tuple[float, int]:
    """
    Return (K, k_star) for finite series z.

    k_star is 0-based index into U (split after local index k_star,
    so first segment is z[: k_star + 1]).

    Uses an O(n) working buffer per split (not a full n×n matrix) so long
    series do not blow RAM / kill the Jupyter kernel.
    """
    m = len(z)
    if m < 2:
        return float("nan"), 0
    U = np.zeros(m - 1, dtype=float)
    # Incremental Mann–Whitney style: update column sums without n×n alloc
    # Fallback safe loop with 1-D broadcasts only
    for k in range(1, m):
        right = z[k:]
        left = z[:k]
        # Chunk left to keep temporary arrays small
        s = 0.0
        chunk = 256
        for i0 in range(0, k, chunk):
            block = left[i0 : i0 + chunk]
            s += float(np.sign(right[:, None] - block[None, :]).sum())
        U[k - 1] = s
    abs_U = np.abs(U)
    k_star = int(np.argmax(abs_U))
    return float(abs_U[k_star]), k_star


def _thin_for_pettitt(values, times=None, max_n: int = 800):
    """Evenly thin a series before O(n²) Pettitt work."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n <= max_n:
        return y, times
    idx = np.linspace(0, n - 1, max_n).astype(int)
    y2 = y[idx]
    if times is None:
        return y2, None
    t = np.asarray(times)
    return y2, t[idx]


def detect_pettitt(values, times=None, *, max_n: int = 800) -> Dict:
    """
    Pettitt (1979) single change-point test.

    Returns index of the most likely change (end of first segment),
    test statistic U, approximate asymptotic p-value, and segment means.

    Long series are evenly thinned to ``max_n`` before the O(n²) scan
    (index/time are mapped back to the thinned series).
    """
    y_full = np.asarray(values, dtype=float)
    y, times = _thin_for_pettitt(y_full, times, max_n=max_n)
    n = len(y)
    out = {
        "method": "pettitt",
        "ok": False,
        "index": None,
        "time": None,
        "statistic": float("nan"),
        "p_value": float("nan"),
        "mean_before": float("nan"),
        "mean_after": float("nan"),
        "n": int(np.sum(np.isfinite(y_full))),
        "n_used": n,
        "message": "",
    }
    finite = np.isfinite(y)
    if finite.sum() < 20:
        out["message"] = "Need ≥ 20 finite points for Pettitt test."
        return out

    idx_map = np.where(finite)[0]
    z = y[finite]
    m = len(z)

    K, k_star = _pettitt_statistic(z)
    denom = m ** 3 + m ** 2
    p = float(2.0 * np.exp(-6.0 * K * K / denom)) if denom > 0 else float("nan")
    p = float(min(max(p, 0.0), 1.0))

    split_local = k_star + 1
    orig_index = int(idx_map[split_local - 1])

    mean_before = float(np.nanmean(y[: orig_index + 1]))
    mean_after = float(np.nanmean(y[orig_index + 1 :])) if orig_index + 1 < n else float("nan")

    change_time = None
    if times is not None and len(times) == n:
        change_time = times[orig_index]

    out.update(
        {
            "ok": True,
            "index": orig_index,
            "time": change_time,
            "statistic": K,
            "p_value": p,
            "mean_before": mean_before,
            "mean_after": mean_after,
            "significant_0_05": bool(p <= 0.05) if np.isfinite(p) else False,
            "message": "",
        }
    )
    return out


def detect_pettitt_bootstrap(
    values,
    times=None,
    *,
    n_boot: int = 200,
    block_size: Optional[int] = None,
    level: float = 0.95,
    seed: Optional[int] = 0,
) -> Dict:
    """
    Pettitt with sampling-based uncertainty.

    - Asymptotic p-value from ``detect_pettitt``
    - Permutation p-value under H0 (shuffle destroys temporal order)
    - Case-resample percentile CI for the change index (and time if given)

    ``n_boot`` is capped at 100 for responsiveness on typical records.
    """
    from src.sampling.bootstrap import choose_block_size, percentile_interval

    # Same thinning as asymptotic Pettitt so bootstrap matches the working series
    y_work, times_work = _thin_for_pettitt(values, times, max_n=800)
    base = detect_pettitt(y_work, times=times_work, max_n=800)
    base["method"] = "pettitt_bootstrap"
    base["bootstrap"] = {
        "ok": False,
        "n_boot": 0,
        "p_value": float("nan"),
        "significant_0_05": False,
        "index_ci": None,
        "time_ci": None,
        "block_size": None,
        "message": "",
    }
    if not base.get("ok"):
        return base

    y = np.asarray(y_work, dtype=float)
    finite = np.isfinite(y)
    idx_map = np.where(finite)[0]
    z = y[finite]
    m = len(z)
    n_boot = int(max(20, min(100, n_boot)))
    rng = np.random.default_rng(seed)
    K_obs = float(base["statistic"])
    bs = int(block_size) if block_size is not None else choose_block_size(m)

    ge = 0
    for _ in range(n_boot):
        K_star, _ = _pettitt_statistic(rng.permutation(z))
        if K_star >= K_obs:
            ge += 1
    p_boot = (ge + 1) / (n_boot + 1)

    # Case-resample observations, restore time order, re-estimate change index
    boot_indices = []
    for _ in range(n_boot):
        draw = np.sort(rng.integers(0, m, size=m))
        _, k_star = _pettitt_statistic(z[draw])
        local = int(draw[min(k_star, m - 1)])
        boot_indices.append(int(idx_map[local]))

    idx_ci = percentile_interval(boot_indices, level=level)
    time_ci = None
    if times_work is not None and len(times_work) == len(y):
        try:
            import pandas as pd

            ts = pd.to_datetime([times_work[i] for i in boot_indices])
            ordinals = np.asarray([t.toordinal() for t in ts], dtype=float)
            t_ci = percentile_interval(ordinals, level=level)
            if t_ci["n"] > 0:
                time_ci = {
                    "lo": str(pd.Timestamp.fromordinal(int(round(t_ci["lo"]))).date()),
                    "hi": str(pd.Timestamp.fromordinal(int(round(t_ci["hi"]))).date()),
                    "median": str(
                        pd.Timestamp.fromordinal(int(round(t_ci["median"]))).date()
                    ),
                    "level": level,
                }
        except Exception:
            time_ci = None

    p_asymp = base.get("p_value")
    base["p_value_asymptotic"] = p_asymp
    base["p_value"] = float(p_boot)
    base["significant_0_05"] = bool(p_boot <= 0.05)
    base["bootstrap"] = {
        "ok": True,
        "n_boot": n_boot,
        "p_value": float(p_boot),
        "p_value_asymptotic": p_asymp,
        "significant_0_05": bool(p_boot <= 0.05),
        "index_ci": {
            "lo": int(round(idx_ci["lo"])) if idx_ci["n"] else None,
            "hi": int(round(idx_ci["hi"])) if idx_ci["n"] else None,
            "median": int(round(idx_ci["median"])) if idx_ci["n"] else None,
            "level": level,
        },
        "time_ci": time_ci,
        "block_size": int(bs),
        "message": "",
    }
    return base


def detect_mean_shift_cusum(values, times=None) -> Dict:
    """
    CUSUM of deviations from the series mean; report argmax |CUSUM|.

    Descriptive locator — not a formal hypothesis test.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    out = {
        "method": "cusum_mean_shift",
        "ok": False,
        "index": None,
        "time": None,
        "cusum_peak": float("nan"),
        "mean_before": float("nan"),
        "mean_after": float("nan"),
        "n": n,
        "message": "",
    }
    if np.sum(np.isfinite(y)) < 20:
        out["message"] = "Need ≥ 20 finite points for CUSUM."
        return out

    mu = float(np.nanmean(y))
    filled = np.where(np.isfinite(y), y, mu)
    cusum = np.cumsum(filled - mu)
    idx = int(np.argmax(np.abs(cusum)))
    peak = float(cusum[idx])
    mean_before = float(np.nanmean(y[: idx + 1]))
    mean_after = float(np.nanmean(y[idx + 1 :])) if idx + 1 < n else float("nan")
    change_time = None
    if times is not None and len(times) == n:
        change_time = times[idx]

    out.update(
        {
            "ok": True,
            "index": idx,
            "time": change_time,
            "cusum_peak": peak,
            "mean_before": mean_before,
            "mean_after": mean_after,
            "message": "",
        }
    )
    return out
