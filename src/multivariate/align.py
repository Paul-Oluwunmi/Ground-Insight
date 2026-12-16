"""
Align groundwater (and optional rainfall) columns onto a common index.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def build_feature_matrix(
    data,
    columns: Sequence[str],
    *,
    datetime_col: str = "DateTime",
    freq: Optional[str] = "D",
    min_complete_rows: int = 30,
) -> Dict:
    """
    Build a complete-case numeric matrix for multivariate analysis.

    Parameters
    ----------
    data : DataFrame-like
        Must contain ``datetime_col`` and the requested ``columns``.
    columns : sequence of str
        Well columns and/or rainfall (e.g. ``mm_Rain``).
    freq : str or None
        If set (default ``'D'``), resample to this frequency (mean).
        ``None`` keeps native timestamps (still requires complete cases).
    min_complete_rows : int
        Minimum rows after dropping incomplete cases.

    Returns
    -------
    dict with keys:
      matrix (n×p ndarray), index (DatetimeIndex), columns (list),
      n, p, dropped_incomplete, ok, message
    """
    cols = [c for c in columns if c]
    if len(cols) < 2:
        return _fail("Select at least two columns.")

    df = _to_pandas(data)
    if datetime_col not in df.columns:
        return _fail(f"Missing '{datetime_col}' column.")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        return _fail(f"Columns not found: {', '.join(missing)}")

    work = df[[datetime_col] + list(cols)].copy()
    work[datetime_col] = pd.to_datetime(work[datetime_col], errors="coerce")
    work = work.dropna(subset=[datetime_col]).sort_values(datetime_col)
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    work = work.set_index(datetime_col)
    if freq:
        work = work.resample(freq).mean()

    before = len(work)
    complete = work.dropna(how="any")
    dropped = int(before - len(complete))

    if len(complete) < min_complete_rows:
        return _fail(
            f"Need ≥ {min_complete_rows} complete rows after alignment; "
            f"got {len(complete)} (dropped {dropped} incomplete)."
        )

    # Drop constant columns (variance 0) — they break correlation/PCA
    keep: List[str] = []
    for c in cols:
        vals = complete[c].to_numpy(dtype=float)
        if np.nanstd(vals) > 0:
            keep.append(c)
    if len(keep) < 2:
        return _fail("Fewer than two non-constant columns after alignment.")

    matrix = complete[keep].to_numpy(dtype=float)
    return {
        "ok": True,
        "message": "",
        "matrix": matrix,
        "index": complete.index,
        "columns": keep,
        "n": int(matrix.shape[0]),
        "p": int(matrix.shape[1]),
        "dropped_incomplete": dropped,
        "frame": complete[keep],
    }


def _to_pandas(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    try:
        import polars as pl

        if isinstance(data, pl.DataFrame):
            return data.to_pandas()
    except Exception:
        pass
    from src.data_loading.utils import polars_to_pandas

    return polars_to_pandas(data)


def _fail(message: str) -> Dict:
    return {
        "ok": False,
        "message": message,
        "matrix": np.empty((0, 0)),
        "index": pd.DatetimeIndex([]),
        "columns": [],
        "n": 0,
        "p": 0,
        "dropped_incomplete": 0,
        "frame": pd.DataFrame(),
    }
