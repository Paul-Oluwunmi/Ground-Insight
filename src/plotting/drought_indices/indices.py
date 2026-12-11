"""
SPI / SGI / RAI / MRAI computation via the spei package.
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
    MIN_RAI_WINDOWS,
    MIN_SPI_WINDOWS,
    RECOMMENDED_REF_YEARS,
    TIMESCALE_DAYS,
)
from .data_prep import (
    daily_series,
    rainfall_daily,
    silence_spei_info_logs,
    to_pandas_frame,
)
from .events import summarise_index
from .reference import sgi_with_reference, spi_with_reference


def compute_sgi(
    data,
    well: str,
    timescale_months: int = 1,
    fit_freq: str = DEFAULT_FIT_FREQ,
    ref_mode: str = DEFAULT_REF_MODE,
    ref_start_year: Optional[int] = None,
    ref_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """Compute Standardized Groundwater Index (SGI) for a well."""
    df = to_pandas_frame(data)
    if well not in df.columns:
        raise ValueError(f"Well '{well}' not found in data")

    daily = daily_series(df, well, how="mean")
    days = TIMESCALE_DAYS.get(timescale_months, 30)
    series = (
        daily.rolling(days, min_periods=max(days // 2, 1)).mean().dropna()
        if days > 1
        else daily
    )

    with silence_spei_info_logs():
        index, ref_meta = sgi_with_reference(
            series,
            fit_freq=fit_freq,
            mode=ref_mode,
            custom_start_year=ref_start_year,
            custom_end_year=ref_end_year,
        )
    extra = dict(ref_meta)
    span = ref_meta.get("record_years") or (None, None)
    if span[0] is not None and span[1] is not None:
        n_years = span[1] - span[0] + 1
        extra["record_length_years"] = n_years
        extra["short_record_warning"] = n_years < RECOMMENDED_REF_YEARS
    summary = summarise_index(index, "SGI", well, timescale_months, extra=extra)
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
    """Compute Standardized Precipitation Index (SPI) from rainfall."""
    df = to_pandas_frame(data)
    daily = rainfall_daily(df, rainfall_column)
    days = TIMESCALE_DAYS.get(timescale_months, 30)
    series = daily.rolling(days, min_periods=max(days // 2, 1)).sum().dropna()
    if len(series) < MIN_SPI_WINDOWS:
        raise ValueError(
            "Insufficient rainfall history for SPI "
            f"(need ≥ {MIN_SPI_WINDOWS} rolling windows; got {len(series)})"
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
    extra = dict(ref_meta)
    span = ref_meta.get("record_years") or (None, None)
    if span[0] is not None and span[1] is not None:
        n_years = span[1] - span[0] + 1
        extra["record_length_years"] = n_years
        extra["short_record_warning"] = n_years < RECOMMENDED_REF_YEARS
    summary = summarise_index(
        index, "SPI", rainfall_column, timescale_months, extra=extra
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

    Uses spei.rai helpers on aggregated rainfall.
    """
    df = to_pandas_frame(data)
    daily = rainfall_daily(df, rainfall_column)
    days = TIMESCALE_DAYS.get(timescale_months, 30)
    series = daily.rolling(days, min_periods=max(days // 2, 1)).sum().dropna()
    if len(series) < MIN_RAI_WINDOWS:
        raise ValueError(
            f"Insufficient rainfall history for RAI "
            f"(need ≥ {MIN_RAI_WINDOWS} rolling windows; got {len(series)})"
        )

    with silence_spei_info_logs():
        index = mrai(series) if modified else rai(series)
    label = "MRAI" if modified else "RAI"
    summary = summarise_index(index, label, rainfall_column, timescale_months)
    return index, summary
