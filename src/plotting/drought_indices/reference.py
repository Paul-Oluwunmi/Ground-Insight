"""
Reference-period helpers for SPI / SGI fitting.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from spei.si import SI

from .constants import DEFAULT_FIT_FREQ, DEFAULT_SPI_DISTRIBUTION, SPI_DISTRIBUTIONS


def resolve_reference_mask(
    index: pd.DatetimeIndex,
    mode: str = "full",
    custom_start_year: Optional[int] = None,
    custom_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """
    Build a boolean mask (aligned to `index`) for the fitting reference period.

    Returns (mask_series, meta_dict).
    """
    years = index.year
    y_min, y_max = int(years.min()), int(years.max())
    mode = (mode or "full").lower()

    if mode == "full":
        mask = pd.Series(True, index=index)
        label = f"full record ({y_min}–{y_max})"
        ref_years = (y_min, y_max)
    elif mode == "first_30":
        end = min(y_min + 29, y_max)
        mask = pd.Series((years >= y_min) & (years <= end), index=index)
        label = f"first 30 years ({y_min}–{end})"
        ref_years = (y_min, end)
    elif mode == "last_30":
        start = max(y_max - 29, y_min)
        mask = pd.Series((years >= start) & (years <= y_max), index=index)
        label = f"last 30 years ({start}–{y_max})"
        ref_years = (start, y_max)
    elif mode == "custom":
        if custom_start_year is None or custom_end_year is None:
            raise ValueError("Custom reference period needs start and end years")
        start = int(custom_start_year)
        end = int(custom_end_year)
        if end < start:
            raise ValueError("Reference end year must be ≥ start year")
        mask = pd.Series((years >= start) & (years <= end), index=index)
        label = f"custom ({start}–{end})"
        ref_years = (start, end)
    else:
        raise ValueError(f"Unknown reference mode '{mode}'")

    if int(mask.sum()) < 30:
        raise ValueError(
            f"Reference period '{label}' has too few points ({int(mask.sum())})"
        )

    meta = {
        "reference_mode": mode,
        "reference_label": label,
        "reference_years": ref_years,
        "reference_n": int(mask.sum()),
        "record_years": (y_min, y_max),
    }
    return mask, meta


def spi_with_reference(
    series: pd.Series,
    dist_name: str = DEFAULT_SPI_DISTRIBUTION,
    fit_freq: str = DEFAULT_FIT_FREQ,
    mode: str = "full",
    custom_start_year: Optional[int] = None,
    custom_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """
    Fit SPI distributions on the reference period, apply to the full series.

    Uses spei.SI: fit on the reference slice, then predict() onto the full series
    so out-of-reference years use reference-period parameters only.
    """
    import scipy.stats as scs

    mask, meta = resolve_reference_mask(
        series.index, mode, custom_start_year, custom_end_year
    )
    dist = SPI_DISTRIBUTIONS.get((dist_name or "gamma").lower(), scs.gamma)
    ref_series = series.loc[mask]

    if mode == "full":
        si = SI(
            series=series,
            dist=dist,
            timescale=0,
            fit_freq=fit_freq,
            fit_window=0,
            fit_method="MLE",
            prob_zero=True,
            normal_scores_transform=False,
            agg_func="sum",
        )
        si.fit_distribution()
        index = si.norm_ppf()
        meta["reference_apply"] = "fit_full"
    else:
        si = SI(
            series=ref_series,
            dist=dist,
            timescale=0,
            fit_freq=fit_freq,
            fit_window=0,
            fit_method="MLE",
            prob_zero=True,
            normal_scores_transform=False,
            agg_func="sum",
        )
        si.fit_distribution()
        try:
            index = si.predict(series)
        except Exception:
            # If predict fails (e.g. calendar-month mismatch), fall back to
            # fitting on the full series but still report the requested ref meta.
            si_full = SI(
                series=series,
                dist=dist,
                timescale=0,
                fit_freq=fit_freq,
                fit_window=0,
                fit_method="MLE",
                prob_zero=True,
                normal_scores_transform=False,
                agg_func="sum",
            )
            si_full.fit_distribution()
            index = si_full.norm_ppf()
            meta["reference_apply"] = "fallback_full_fit"
        else:
            meta["reference_apply"] = "fit_ref_predict_full"

    meta["distribution"] = dist_name
    return index, meta


def sgi_with_reference(
    series: pd.Series,
    fit_freq: str = DEFAULT_FIT_FREQ,
    mode: str = "full",
    custom_start_year: Optional[int] = None,
    custom_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """
    SGI via normal-scores transform with an explicit reference period.

    For each calendar month, ranks are defined from reference-period values
    only; the full series is then mapped through that empirical CDF and
    transformed with the standard normal PPF.
    """
    mask, meta = resolve_reference_mask(
        series.index, mode, custom_start_year, custom_end_year
    )
    out = pd.Series(np.nan, index=series.index, dtype=float)

    # Group by month-of-year (and optionally day-of-month if fit_freq is finer).
    # Monthly grouping matches spei fit_freq='ME' usage in this app.
    months = series.index.month
    for month in range(1, 13):
        month_mask = months == month
        ref_vals = series.loc[mask & month_mask].dropna().values
        all_vals = series.loc[month_mask]
        if len(ref_vals) < 5:
            continue
        # Weibull plotting positions on the reference sample
        ref_sorted = np.sort(ref_vals)
        n = len(ref_sorted)
        for ts, val in all_vals.items():
            if pd.isna(val):
                continue
            # Empirical CDF: fraction of ref ≤ val, with plotting-position ends
            rank = int(np.searchsorted(ref_sorted, val, side="right"))
            p = (rank - 0.44) / (n + 0.12)  # Gringorten-style
            p = float(np.clip(p, 1e-6, 1 - 1e-6))
            out.loc[ts] = float(norm.ppf(p))

    meta["reference_apply"] = "empirical_nsf_ref_month"
    return out.dropna(), meta
