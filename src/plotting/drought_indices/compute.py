"""
Public drought-computation facade and index dispatcher.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd

from .constants import SPI_DISTRIBUTIONS, TIMESCALE_MONTHS
from .events import extract_drought_events, monthly_index_matrix, summarise_index
from .indices import compute_rai, compute_sgi, compute_spi

__all__ = [
    "TIMESCALE_MONTHS",
    "SPI_DISTRIBUTIONS",
    "compute_sgi",
    "compute_spi",
    "compute_rai",
    "compute_index",
    "extract_drought_events",
    "monthly_index_matrix",
    "summarise_index",
]


def compute_index(
    data,
    index_type: str,
    well: Optional[str] = None,
    timescale_months: int = 1,
    dist_name: str = "gamma",
    ref_mode: str = "full",
    ref_start_year: Optional[int] = None,
    ref_end_year: Optional[int] = None,
) -> Tuple[pd.Series, Dict]:
    """Dispatch SPI / SGI / RAI / MRAI computation."""
    index_type = (index_type or "SGI").upper()
    if index_type == "SPI":
        return compute_spi(
            data,
            timescale_months=timescale_months,
            dist_name=dist_name,
            ref_mode=ref_mode,
            ref_start_year=ref_start_year,
            ref_end_year=ref_end_year,
        )
    if index_type == "SGI":
        if not well:
            raise ValueError("A well must be selected for SGI")
        return compute_sgi(
            data,
            well=well,
            timescale_months=timescale_months,
            ref_mode=ref_mode,
            ref_start_year=ref_start_year,
            ref_end_year=ref_end_year,
        )
    if index_type == "RAI":
        return compute_rai(data, timescale_months=timescale_months, modified=False)
    if index_type == "MRAI":
        return compute_rai(data, timescale_months=timescale_months, modified=True)
    raise ValueError(f"Unsupported index type: {index_type}")
