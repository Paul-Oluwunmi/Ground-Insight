"""
Smoke checks for rainfall–GW response and change-point modules
(not named test_*.py — gitignore).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.changepoint import detect_mean_shift_cusum, detect_pettitt
from src.hydrology import analyse_rainfall_groundwater_response
from src.hydrology.rainfall_response import cross_correlation_by_lag


def test_cross_corr_peak_lag():
    rng = np.random.default_rng(0)
    n = 400
    rain = rng.exponential(2.0, size=n)
    rain[rain < 1.0] = 0.0
    true_lag = 5
    level = np.zeros(n)
    for t in range(true_lag, n):
        level[t] = 0.6 * level[t - 1] + 0.4 * rain[t - true_lag]
    level += rng.normal(0, 0.05, size=n)

    xcorr = cross_correlation_by_lag(rain, level, max_lag_days=30)
    assert xcorr["peak_lag"] is not None
    assert abs(xcorr["peak_lag"] - true_lag) <= 2
    assert xcorr["peak_correlation"] > 0.3


def test_analyse_response_end_to_end():
    dates = pd.date_range("2018-01-01", periods=365, freq="D")
    rng = np.random.default_rng(1)
    rain = rng.exponential(1.5, size=len(dates))
    rain[rain < 0.8] = 0.0
    level = np.cumsum(0.05 * rain - 0.02) + 10.0 + rng.normal(0, 0.02, size=len(dates))
    df = pd.DataFrame({"DateTime": dates, "WellA": level, "mm_Rain": rain})
    res = analyse_rainfall_groundwater_response(df, "WellA", max_lag_days=40)
    assert res["ok"]
    assert res["n_days"] >= 300
    assert res["cross_correlation"]["peak_lag"] is not None


def test_pettitt_detects_mean_shift():
    rng = np.random.default_rng(2)
    n = 200
    y = np.concatenate(
        [rng.normal(0.0, 0.5, size=n // 2), rng.normal(3.0, 0.5, size=n // 2)]
    )
    times = pd.date_range("2020-01-01", periods=n, freq="D").to_numpy()
    out = detect_pettitt(y, times=times)
    assert out["ok"]
    assert abs(out["index"] - (n // 2 - 1)) <= 8
    assert out["p_value"] < 0.05
    assert out["mean_after"] > out["mean_before"]


def test_cusum_locates_shift():
    rng = np.random.default_rng(3)
    n = 180
    y = np.concatenate(
        [rng.normal(1.0, 0.3, size=80), rng.normal(-1.0, 0.3, size=n - 80)]
    )
    out = detect_mean_shift_cusum(y)
    assert out["ok"]
    assert abs(out["index"] - 79) <= 15


def main():
    test_cross_corr_peak_lag()
    print("OK cross_corr_peak_lag")
    test_analyse_response_end_to_end()
    print("OK analyse_response_end_to_end")
    test_pettitt_detects_mean_shift()
    print("OK pettitt_detects_mean_shift")
    test_cusum_locates_shift()
    print("OK cusum_locates_shift")
    print("All rainfall–GW / change-point checks passed.")


if __name__ == "__main__":
    main()
