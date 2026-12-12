"""
SPI / SGI / RAI / MRAI computation on monthly values.

Every index is built from one value per calendar month (rainfall totals or
mean groundwater level), aggregated over the chosen timescale. Months with too
little data are missing (NaN) — never filled with zero.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd
from spei.rai import mrai, rai

from .constants import (
    DEFAULT_FIT_FREQ,
    DEFAULT_RAINFALL_COLUMN,
    DEFAULT_REF_MODE,
    DEFAULT_SPI_DISTRIBUTION,
    MIN_RAI_MONTHS,
    MIN_SPI_MONTHS,
    RECOMMENDED_REF_YEARS,
    TIMESCALE_MONTHS,
)
from .data_prep import (
    groundwater_monthly,
    rainfall_monthly,
    rolling_months,
    silence_spei_info_logs,
    to_pandas_frame,
)
from .events import summarise_index
from .reference import sgi_with_reference, spi_with_reference


def _timescale(timescale_months: int) -> int:
    return int(TIMESCALE_MONTHS.get(int(timescale_months), int(timescale_months)))


def _record_extra(ref_meta: Dict, n_missing: int) -> Dict:
    extra = dict(ref_meta)
    extra["n_months_missing"] = int(n_missing)
    span = ref_meta.get("record_years") or (None, None)
    if span[0] is not None and span[1] is not None:
        n_years = span[1] - span[0] + 1
        extra["record_length_years"] = n_years
        extra["short_record_warning"] = n_years < RECOMMENDED_REF_YEARS
    return extra


def compute_sgi(
    data,
    well: str,
    timescale_months: int = 1,
    fit_freq: str = DEFAULT_FIT_FREQ,
    ref_mode: str = DEFAULT_REF_MODE,
    ref_start_year: Optional[int] = None,
    ref_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """Compute Standardised Groundwater Index (SGI) for a well (monthly)."""
    df = to_pandas_frame(data)
    if well not in df.columns:
        raise ValueError(f"Well '{well}' not found in data")

    monthly = groundwater_monthly(df, well)
    series = rolling_months(monthly, _timescale(timescale_months), "mean")
    n_missing = int(monthly.isna().sum())

    with silence_spei_info_logs():
        index, ref_meta = sgi_with_reference(
            series,
            fit_freq=fit_freq,
            mode=ref_mode,
            custom_start_year=ref_start_year,
            custom_end_year=ref_end_year,
        )
    summary = summarise_index(
        index, "SGI", well, timescale_months, extra=_record_extra(ref_meta, n_missing)
    )
    return index, summary


def compute_spi(
    data,
    timescale_months: int = 1,
    fit_freq: str = DEFAULT_FIT_FREQ,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
    dist_name: str = DEFAULT_SPI_DISTRIBUTION,
    ref_mode: str = DEFAULT_REF_MODE,
    ref_start_year: Optional[int] = None,
    ref_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """Compute Standardised Precipitation Index (SPI) from monthly rainfall."""
    df = to_pandas_frame(data)
    monthly = rainfall_monthly(df, rainfall_column)
    series = rolling_months(monthly, _timescale(timescale_months), "sum")
    n_missing = int(monthly.isna().sum())
    if len(series) < MIN_SPI_MONTHS:
        raise ValueError(
            "Insufficient rainfall history for SPI "
            f"(need ≥ {MIN_SPI_MONTHS} complete months; got {len(series)})"
        )

    with silence_spei_info_logs():
        index, ref_meta = spi_with_reference(
            series,
            dist_name=dist_name,
            fit_freq=fit_freq,
            mode=ref_mode,
            custom_start_year=ref_start_year,
            custom_end_year=ref_end_year,
        )
    spread = float(index.std())
    if not 0.8 <= spread <= 1.2:
        note = (
            f"Fit looks unstable: the SPI standard deviation is {spread:.2f} "
            "(it should be close to 1). Short records suit the gamma distribution best; "
            "try Gamma or a longer reference period."
        )
        prior = ref_meta.get("reference_warning")
        ref_meta["reference_warning"] = f"{prior} {note}" if prior else note
    summary = summarise_index(
        index,
        "SPI",
        rainfall_column,
        timescale_months,
        extra=_record_extra(ref_meta, n_missing),
    )
    return index, summary


def compute_rai(
    data,
    timescale_months: int = 1,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
    modified: bool = False,
) -> Tuple[pd.Series, Dict]:
    """
    Compute Rainfall Anomaly Index (RAI) or Modified RAI (MRAI).

    Both are applied to monthly rainfall totals (aggregated over the timescale).
    RAI (van Rooy) ranks against the whole record; MRAI works per calendar month.
    """
    df = to_pandas_frame(data)
    monthly = rainfall_monthly(df, rainfall_column)
    series = rolling_months(monthly, _timescale(timescale_months), "sum")
    n_missing = int(monthly.isna().sum())
    if len(series) < MIN_RAI_MONTHS:
        raise ValueError(
            f"Insufficient rainfall history for RAI "
            f"(need ≥ {MIN_RAI_MONTHS} complete months; got {len(series)})"
        )

    with silence_spei_info_logs():
        index = mrai(series) if modified else rai(series)
    label = "MRAI" if modified else "RAI"
    years = series.index.year
    extra = {
        "n_months_missing": n_missing,
        "record_years": (int(years.min()), int(years.max())),
    }
    summary = summarise_index(index, label, rainfall_column, timescale_months, extra=extra)
    return index, summary
