"""
Bootstrap resampling helpers for uncertainty estimates.

Includes IID bootstrap and a simple moving-block bootstrap for
autocorrelated series (common for groundwater levels).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def bootstrap_indices(
    n: int,
    *,
    n_boot: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """IID bootstrap index matrix shaped (n_boot, n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = rng or np.random.default_rng()
    return rng.integers(0, n, size=(int(n_boot), n))


def block_bootstrap_indices(
    n: int,
    *,
    n_boot: int = 200,
    block_size: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Moving-block bootstrap indices (with wrap-around), shape (n_boot, n).

    Default block length ≈ sqrt(n), clipped to [2, n].
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = rng or np.random.default_rng()
    if block_size is None:
        block_size = int(max(2, min(n, round(np.sqrt(n)))))
    else:
        block_size = int(max(1, min(n, block_size)))

    n_boot = int(n_boot)
    out = np.empty((n_boot, n), dtype=int)
    n_blocks = int(np.ceil(n / block_size))
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = []
        for s in starts:
            idx.extend((np.arange(block_size) + int(s)) % n)
        out[b] = np.asarray(idx[:n], dtype=int)
    return out


def resample_values(
    values,
    indices: np.ndarray,
) -> np.ndarray:
    """Apply bootstrap index matrix to a 1-D series → (n_boot, n)."""
    y = np.asarray(values, dtype=float)
    return y[indices]


def percentile_interval(
    samples: Sequence[float],
    *,
    level: float = 0.95,
) -> Dict:
    """
    Percentile confidence interval from bootstrap samples.

    Returns dict with mean, median, lo, hi, level, n.
    """
    x = np.asarray(samples, dtype=float)
    x = x[np.isfinite(x)]
    out = {
        "mean": float("nan"),
        "median": float("nan"),
        "lo": float("nan"),
        "hi": float("nan"),
        "level": float(level),
        "n": int(len(x)),
    }
    if len(x) == 0:
        return out
    alpha = (1.0 - float(level)) / 2.0
    out.update(
        {
            "mean": float(np.mean(x)),
            "median": float(np.median(x)),
            "lo": float(np.quantile(x, alpha)),
            "hi": float(np.quantile(x, 1.0 - alpha)),
        }
    )
    return out


def choose_block_size(n: int) -> int:
    """Default block length for autocorrelated series."""
    return int(max(2, min(n, round(np.sqrt(max(n, 1))))))
