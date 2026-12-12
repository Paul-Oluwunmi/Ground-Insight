"""
Reference-period helpers for SPI / SGI fitting.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from spei.si import SI

from .constants import (
    DEFAULT_FIT_FREQ,
    DEFAULT_SPI_DISTRIBUTION,
    MIN_SGI_PER_MONTH,
    SPI_DISTRIBUTIONS,
)


class _FixedLocDist:
    """
    Wrap a scipy distribution so fitting uses location = 0 and only non-zero values.

    This is the standard two-parameter fit for SPI (gamma, log-normal, log-logistic).
    A free location parameter is unstable on short monthly samples and can produce
    absurd values (|SPI| > 5). The probability of zero is handled separately.
    """

    def __init__(self, base):
        self._base = base
        self.name = base.name

    def fit(self, data, *args, **kwargs):
        vals = np.asarray(data, dtype=float)
        vals = vals[vals > 0]
        return self._base.fit(vals, *args, floc=0, **kwargs)

    def __getattr__(self, item):
        return getattr(self._base, item)


_FIXED_LOC_DISTS = {"gamma", "fisk", "lognorm"}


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

    series = series.dropna()
    mask, meta = resolve_reference_mask(
        series.index, mode, custom_start_year, custom_end_year
    )
    key = (dist_name or "gamma").lower()
    dist = SPI_DISTRIBUTIONS.get(key, scs.gamma)
    if key in _FIXED_LOC_DISTS or key not in SPI_DISTRIBUTIONS:
        dist = _FixedLocDist(dist)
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
            meta["reference_warning"] = (
                "The reference-period fit could not be applied to the full record, "
                "so SPI was fitted on the FULL record instead of the selected "
                "reference period."
            )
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

    `series` holds one value per calendar month. For each calendar month, ranks
    are defined from reference-period values only; the full series is then mapped
    through that empirical CDF (Gringorten plotting positions) and transformed
    with the standard normal PPF. Values outside the reference range take the
    sample's most extreme plotting position.
    """
    series = series.dropna()
    mask, meta = resolve_reference_mask(
        series.index, mode, custom_start_year, custom_end_year
    )
    out = pd.Series(np.nan, index=series.index, dtype=float)

    months = series.index.month
    skipped = []
    for month in range(1, 13):
        month_mask = months == month
        ref_vals = series.loc[mask & month_mask].values
        if len(ref_vals) < MIN_SGI_PER_MONTH:
            if month_mask.any():
                skipped.append(month)
            continue
        ref_sorted = np.sort(ref_vals)
        n = len(ref_sorted)
        vals = series.loc[month_mask].values
        rank = np.clip(np.searchsorted(ref_sorted, vals, side="right"), 1, n)
        p = (rank - 0.44) / (n + 0.12)
        out.loc[month_mask] = norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))

    out = out.dropna()
    if out.empty:
        raise ValueError(
            f"Not enough data for SGI: each calendar month needs at least "
            f"{MIN_SGI_PER_MONTH} values in the reference period."
        )
    if skipped:
        meta["reference_warning"] = (
            "Calendar months with fewer than "
            f"{MIN_SGI_PER_MONTH} reference values were skipped: "
            + ", ".join(str(m) for m in skipped)
            + "."
        )
    meta["reference_apply"] = "empirical_nsf_ref_month"
    return out, meta
