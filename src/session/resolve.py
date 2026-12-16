"""
Helpers so analysis tools prefer the in-memory workspace when seeded.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from .workspace import get_workspace


def resolve_analysis_data(data, well_columns: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """
    If the workspace has wells, return that frame (includes published mm_Rain).
    Otherwise fall back to the caller-supplied data.
    """
    ws = get_workspace()
    if ws.has_wells():
        frame = ws.analysis_frame()
        cols = ws.well_columns() or list(well_columns)
        return frame, cols

    if isinstance(data, pd.DataFrame):
        return data.copy(), list(well_columns)
    try:
        import polars as pl

        if isinstance(data, pl.DataFrame):
            return data.to_pandas(), list(well_columns)
    except Exception:
        pass
    from src.data_loading.utils import polars_to_pandas

    return polars_to_pandas(data), list(well_columns)
