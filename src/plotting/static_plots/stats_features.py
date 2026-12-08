"""
Curated time-series statistics for the static hydrograph table.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from tsfresh.feature_extraction import feature_calculators as fc

def _finite(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y[np.isfinite(y)]


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "—"
    if abs(v - round(v)) < 1e-12 and abs(v) < 1e12:
        return str(int(round(v)))
    return f"{v:.{digits}f}"


def _safe_call(fn, default: Any = float("nan")):
    try:
        return fn()
    except Exception:
        return default


def _combiner_value(result, default: Any = float("nan")):
    if isinstance(result, list) and result:
        item = result[0]
        return item[1] if isinstance(item, tuple) else item
    return result if result is not None else default


def compute_series_stats(
    values,
    times=None,
    *,
    interval_label: str = "Original Data",
    series_label: str = "",
    n_nan: int | None = None,
) -> List[Tuple[str, str]]:
    """Return ordered (name, display_value) rows for the Dash table."""
    raw = np.asarray(values, dtype=float)
    y_full = _finite(raw)
    n_full = int(len(y_full))
    nan_count = int(n_nan) if n_nan is not None else int(np.isnan(raw).sum())
    rows: List[Tuple[str, str]] = [
        ("Well", series_label or "—"),
        ("Interval", interval_label),
        ("Count (n)", str(n_full)),
    ]

    if times is not None and len(times) and n_full:
        t = pd.to_datetime(np.asarray(times))
        if len(t) == len(raw):
            t = t[np.isfinite(raw)]
        if len(t):
            rows.append(("Start", str(pd.Timestamp(t[0]).date())))
            rows.append(("End", str(pd.Timestamp(t[-1]).date())))

    y = y_full
    rows.append(("Number of NaN values", str(nan_count)))

    if n_full < 2:
        rows.append(("Note", "Need at least 2 finite points"))
        return rows

    mean_y = float(np.mean(y))
    std_y = float(np.std(y))

    rows.extend(
        [
            ("Mean", _fmt(mean_y)),
            ("Median", _fmt(np.median(y))),
            ("Minimum", _fmt(np.min(y))),
            ("Maximum", _fmt(np.max(y))),
            ("Absolute maximum", _fmt(np.max(np.abs(y)))),
            ("Range", _fmt(np.max(y) - np.min(y))),
            ("Standard deviation", _fmt(std_y)),
            ("Variance", _fmt(np.var(y))),
            ("RMS", _fmt(np.sqrt(np.mean(np.square(y))))),
            ("Sum", _fmt(np.sum(y))),
            ("Absolute energy", _fmt(float(np.sum(np.square(y))))),
            (
                "Variation coefficient",
                _fmt(std_y / mean_y if mean_y != 0 else float("nan")),
            ),
        ]
    )

    for label, q in [("P10", 0.1), ("Q1 (P25)", 0.25), ("Q3 (P75)", 0.75), ("P90", 0.9)]:
        rows.append((label, _fmt(np.quantile(y, q))))
    rows.append(("IQR", _fmt(np.quantile(y, 0.75) - np.quantile(y, 0.25))))

    rows.append(("Skewness", _fmt(_safe_call(lambda: fc.skewness(y)))))
    rows.append(("Kurtosis", _fmt(_safe_call(lambda: fc.kurtosis(y)))))
    rows.append(
        (
            "Looks symmetric (r=0.1)",
            _fmt(
                _combiner_value(
                    _safe_call(lambda: fc.symmetry_looking(y, [{"r": 0.1}]), default=None),
                    default=None,
                )
            ),
        )
    )

    rows.append(("Mean abs. change", _fmt(_safe_call(lambda: fc.mean_abs_change(y)))))
    rows.append(("Mean change", _fmt(_safe_call(lambda: fc.mean_change(y)))))
    rows.append(
        ("Abs. sum of changes", _fmt(_safe_call(lambda: fc.absolute_sum_of_changes(y))))
    )
    rows.append(
        (
            "Mean 2nd derivative",
            _fmt(_safe_call(lambda: fc.mean_second_derivative_central(y))),
        )
    )
    rows.append(
        (
            "Longest strike above mean",
            _fmt(_safe_call(lambda: fc.longest_strike_above_mean(y))),
        )
    )
    rows.append(
        (
            "Longest strike below mean",
            _fmt(_safe_call(lambda: fc.longest_strike_below_mean(y))),
        )
    )
    rows.append(("Count above mean", _fmt(_safe_call(lambda: fc.count_above_mean(y)))))
    rows.append(("Count below mean", _fmt(_safe_call(lambda: fc.count_below_mean(y)))))
    rows.append(
        (
            "Crossings of mean",
            _fmt(_safe_call(lambda: fc.number_crossing_m(y, mean_y))),
        )
    )
    rows.append(
        ("Number of peaks (n=1)", _fmt(_safe_call(lambda: fc.number_peaks(y, 1))))
    )
    rows.append(
        ("Number of peaks (n=3)", _fmt(_safe_call(lambda: fc.number_peaks(y, 3))))
    )
    rows.append(
        (
            "Mean of 5 absolute maxima",
            _fmt(_safe_call(lambda: fc.mean_n_absolute_max(y, 5))),
        )
    )

    # Relative locations (0–1 along the series)
    rows.append(
        (
            "First loc. of maximum",
            _fmt(_safe_call(lambda: fc.first_location_of_maximum(y))),
        )
    )
    rows.append(
        (
            "First loc. of minimum",
            _fmt(_safe_call(lambda: fc.first_location_of_minimum(y))),
        )
    )
    rows.append(
        (
            "Last loc. of maximum",
            _fmt(_safe_call(lambda: fc.last_location_of_maximum(y))),
        )
    )
    rows.append(
        (
            "Last loc. of minimum",
            _fmt(_safe_call(lambda: fc.last_location_of_minimum(y))),
        )
    )
    rows.append(
        (
            "Index mass quantile (q=0.5)",
            _fmt(
                _combiner_value(
                    _safe_call(
                        lambda: fc.index_mass_quantile(y, [{"q": 0.5}]), default=None
                    )
                )
            ),
        )
    )

    rows.append(
        (
            "Large std (r=0.25)",
            _fmt(_safe_call(lambda: fc.large_standard_deviation(y, 0.25))),
        )
    )
    rows.append(
        (
            "Variance > std",
            _fmt(_safe_call(lambda: fc.variance_larger_than_standard_deviation(y))),
        )
    )
    rows.append(
        (
            "Ratio beyond 2σ",
            _fmt(_safe_call(lambda: fc.ratio_beyond_r_sigma(y, 2))),
        )
    )
    rows.append(("Has duplicate", _fmt(_safe_call(lambda: fc.has_duplicate(y)))))
    rows.append(
        ("Has duplicate max", _fmt(_safe_call(lambda: fc.has_duplicate_max(y))))
    )
    rows.append(
        ("Has duplicate min", _fmt(_safe_call(lambda: fc.has_duplicate_min(y))))
    )
    rows.append(
        (
            "% reoccurring values",
            _fmt(
                _safe_call(lambda: fc.percentage_of_reoccurring_values_to_all_values(y))
            ),
        )
    )
    rows.append(
        (
            "Unique value ratio",
            _fmt(
                _safe_call(lambda: fc.ratio_value_number_to_time_series_length(y))
            ),
        )
    )

    rows.append(
        ("Binned entropy", _fmt(_safe_call(lambda: fc.binned_entropy(y, 10))))
    )
    rows.append(("Autocorr lag 1", _fmt(_safe_call(lambda: fc.autocorrelation(y, 1)))))
    if len(y) > 10:
        rows.append(
            ("Autocorr lag 7", _fmt(_safe_call(lambda: fc.autocorrelation(y, 7))))
        )

    x_idx = np.arange(len(y), dtype=float)
    x_c = x_idx - float(np.mean(x_idx))
    y_c = y - mean_y
    denom = float(np.sum(np.square(x_c)))
    slope = float(np.sum(x_c * y_c) / denom) if denom > 0 else float("nan")
    rows.append(("Linear trend slope", _fmt(slope, digits=6)))

    return rows


def stats_rows_to_dict(rows: List[Tuple[str, str]]) -> Dict[str, str]:
    return {k: v for k, v in rows}
