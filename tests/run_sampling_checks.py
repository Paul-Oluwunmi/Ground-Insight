"""
Smoke checks for sampling helpers and bootstrap Pettitt
(not named test_*.py — gitignore).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.changepoint import detect_pettitt, detect_pettitt_bootstrap
from src.plotting.anomaly_detection.resample_series import aggregate_series
from src.sampling import block_bootstrap_indices, bootstrap_indices, percentile_interval


def test_bootstrap_shapes():
    idx = bootstrap_indices(50, n_boot=30, rng=np.random.default_rng(0))
    assert idx.shape == (30, 50)
    bidx = block_bootstrap_indices(50, n_boot=20, block_size=5, rng=np.random.default_rng(1))
    assert bidx.shape == (20, 50)


def test_percentile_interval():
    ci = percentile_interval(np.arange(100, dtype=float), level=0.9)
    assert ci["n"] == 100
    assert ci["lo"] < ci["median"] < ci["hi"]


def test_aggregate_daily():
    times = pd.date_range("2020-01-01", periods=48, freq="h")
    values = np.arange(48, dtype=float)
    t2, y2 = aggregate_series(times, values, freq="D")
    assert len(y2) == 2


def test_bootstrap_pettitt_flags_shift():
    rng = np.random.default_rng(4)
    n = 160
    y = np.concatenate(
        [rng.normal(0.0, 0.4, size=n // 2), rng.normal(2.5, 0.4, size=n // 2)]
    )
    times = pd.date_range("2021-01-01", periods=n, freq="D").to_numpy()
    base = detect_pettitt(y, times=times)
    boot = detect_pettitt_bootstrap(y, times=times, n_boot=80, seed=4)
    assert base["ok"] and boot["ok"]
    assert boot["bootstrap"]["ok"]
    assert boot["p_value"] < 0.05
    assert boot["bootstrap"]["index_ci"]["lo"] is not None
    assert boot["bootstrap"]["time_ci"] is not None


def main():
    test_bootstrap_shapes()
    print("OK bootstrap_shapes")
    test_percentile_interval()
    print("OK percentile_interval")
    test_aggregate_daily()
    print("OK aggregate_daily")
    test_bootstrap_pettitt_flags_shift()
    print("OK bootstrap_pettitt_flags_shift")
    print("All sampling checks passed.")


if __name__ == "__main__":
    main()
