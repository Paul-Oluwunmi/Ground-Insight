"""
Extended Mann-Kendall tests for Interactive (pymannkendall).

- Hamed–Rao (autocorrelation-robust)
- Yue–Wang (autocorrelation-robust)
- Sen’s slope (rate of change)
"""

from __future__ import annotations

from typing import Dict, List, Optional, TypedDict

import pandas as pd
import pymannkendall as mk

from src.plotting.mann_kendall.utils import (
    convert_slope_to_mm_per_year,
    generate_well_display_name,
)


class SenSlopeFit(TypedDict):
    index: pd.DatetimeIndex
    slope: float
    intercept: float
    mm_year: Optional[float]


def prepare_analysis_series(
    series: pd.Series,
    *,
    use_rolling_mean: bool = True,
    rolling_window: int = 7,
    ignore_zeros: bool = False,
) -> pd.Series:
    """Clean series for MK / Sen tests (zeros optional; then optional rolling mean)."""
    s = series.dropna()
    if ignore_zeros:
        s = s[s != 0].dropna()
    if use_rolling_mean and rolling_window and rolling_window > 1 and len(s) >= rolling_window:
        s = s.rolling(window=int(rolling_window), center=False).mean().dropna()
    return s


def _slope_mm_year(slope, resample_freq: str):
    val = convert_slope_to_mm_per_year(slope, resample_freq)
    if val == "N/A" or val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _mk_result_row(
    display: str,
    result,
    *,
    n_points: int,
    original_n: int,
    resample_freq: str,
    rolling_window: int,
    use_rolling_mean: bool,
    ignore_zeros: bool,
    method_label: str,
) -> dict:
    slope = getattr(result, "slope", None)
    trend = getattr(result, "trend", "N/A")
    p_value = getattr(result, "p", None)
    return {
        "Well": display,
        "Method": method_label,
        "Trend": trend,
        "P-value": p_value,
        "Tau": getattr(result, "Tau", None),
        "Z-score": getattr(result, "z", None),
        "Slope (m/day)": slope,
        "Slope (mm/year)": _slope_mm_year(slope, resample_freq),
        "Interpretation": trend,
        "N Points": n_points,
        "Original N Points": original_n,
        "Rolling Window": rolling_window if use_rolling_mean else "N/A",
        "Zeros excluded": "Yes" if ignore_zeros else "No",
        "Error Message": "None",
    }


def variant_mk_table(
    frame: pd.DataFrame,
    wells: List[str],
    variant: str,
    mapping_dict: Optional[dict] = None,
    *,
    alpha: float = 0.05,
    resample_freq: str = "D",
    use_rolling_mean: bool = True,
    rolling_window: int = 7,
    ignore_zeros: bool = False,
) -> pd.DataFrame:
    """
    Run Hamed–Rao or Yue–Wang MK for each well (pymannkendall).

    ``variant``: ``hamed_rao`` | ``yue_wang``
    """
    if variant == "hamed_rao":
        test_fn = mk.hamed_rao_modification_test
        label = "Hamed–Rao MK"
    elif variant == "yue_wang":
        test_fn = mk.yue_wang_modification_test
        label = "Yue–Wang MK"
    else:
        raise ValueError(f"Unknown MK variant: {variant}")

    rows = []
    for well in wells:
        display = generate_well_display_name(well, mapping_dict)
        if well not in frame.columns:
            rows.append(
                {
                    "Well": display,
                    "Method": label,
                    "Trend": "error",
                    "Error Message": f"Well not found: {well}",
                }
            )
            continue
        raw = frame[well].dropna()
        if resample_freq and isinstance(raw.index, pd.DatetimeIndex):
            raw = raw.resample(resample_freq).mean().dropna()
        original_n = len(raw)
        series = prepare_analysis_series(
            raw,
            use_rolling_mean=use_rolling_mean,
            rolling_window=rolling_window,
            ignore_zeros=ignore_zeros,
        )
        if len(series) < 3:
            rows.append(
                {
                    "Well": display,
                    "Method": label,
                    "Trend": "no trend",
                    "P-value": 1.0,
                    "N Points": len(series),
                    "Original N Points": original_n,
                    "Error Message": "Insufficient data (need ≥ 3 points)",
                }
            )
            continue
        try:
            result = test_fn(series.to_numpy(dtype=float), alpha=alpha)
            rows.append(
                _mk_result_row(
                    display,
                    result,
                    n_points=len(series),
                    original_n=original_n,
                    resample_freq=resample_freq,
                    rolling_window=rolling_window,
                    use_rolling_mean=use_rolling_mean,
                    ignore_zeros=ignore_zeros,
                    method_label=label,
                )
            )
        except Exception as exc:
            rows.append(
                {
                    "Well": display,
                    "Method": label,
                    "Trend": "error",
                    "Error Message": str(exc),
                }
            )
    return pd.DataFrame(rows)


def sen_slope_fit(
    series: pd.Series,
    *,
    resample_freq: str = "D",
    use_rolling_mean: bool = True,
    rolling_window: int = 7,
    ignore_zeros: bool = False,
) -> Optional[SenSlopeFit]:
    """
    Sen’s slope fit for the Interactive level plot.

    Uses the same resample / rolling / ignore-zeros path as the Sen’s slope table.
    Slope and intercept are in sequential-index units (0..n-1), matching pymannkendall.
    """
    raw = series.dropna()
    if raw.empty:
        return None
    if resample_freq and isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.resample(resample_freq).mean().dropna()
    analysis = prepare_analysis_series(
        raw,
        use_rolling_mean=use_rolling_mean,
        rolling_window=rolling_window,
        ignore_zeros=ignore_zeros,
    )
    if len(analysis) < 2:
        return None
    try:
        result = mk.sens_slope(analysis.to_numpy(dtype=float))
        return {
            "index": pd.DatetimeIndex(analysis.index),
            "slope": float(result.slope),
            "intercept": float(result.intercept),
            "mm_year": _slope_mm_year(float(result.slope), resample_freq),
        }
    except Exception:
        return None


def sen_slope_table(
    frame: pd.DataFrame,
    wells: List[str],
    mapping_dict: Optional[dict] = None,
    *,
    resample_freq: str = "D",
    use_rolling_mean: bool = True,
    rolling_window: int = 7,
    ignore_zeros: bool = False,
) -> pd.DataFrame:
    """Sen’s slope with mm/year conversion."""
    rows = []
    for well in wells:
        display = generate_well_display_name(well, mapping_dict)
        if well not in frame.columns:
            rows.append({"Well": display, "Error": f"Well not found: {well}"})
            continue
        raw = frame[well].dropna()
        if resample_freq and isinstance(raw.index, pd.DatetimeIndex):
            raw = raw.resample(resample_freq).mean().dropna()
        original_n = len(raw)
        series = prepare_analysis_series(
            raw,
            use_rolling_mean=use_rolling_mean,
            rolling_window=rolling_window,
            ignore_zeros=ignore_zeros,
        )
        if len(series) < 2:
            rows.append(
                {
                    "Well": display,
                    "Sen slope (m/day)": None,
                    "Slope (mm/year)": None,
                    "Intercept": None,
                    "N Points": len(series),
                    "Original N Points": original_n,
                    "Rolling Window": rolling_window if use_rolling_mean else "N/A",
                    "Zeros excluded": "Yes" if ignore_zeros else "No",
                    "Error": "Insufficient data",
                }
            )
            continue
        try:
            result = mk.sens_slope(series.to_numpy(dtype=float))
            slope = float(result.slope)
            mm_year = _slope_mm_year(slope, resample_freq)
            direction = (
                "increasing"
                if slope > 0
                else ("decreasing" if slope < 0 else "no change")
            )
            rows.append(
                {
                    "Well": display,
                    "Sen slope (m/day)": slope,
                    "Slope (mm/year)": mm_year,
                    "Intercept": float(result.intercept),
                    "Direction": direction,
                    "N Points": len(series),
                    "Original N Points": original_n,
                    "Rolling Window": rolling_window if use_rolling_mean else "N/A",
                    "Zeros excluded": "Yes" if ignore_zeros else "No",
                    "Error": "None",
                }
            )
        except Exception as exc:
            rows.append({"Well": display, "Error": str(exc)})
    return pd.DataFrame(rows)
