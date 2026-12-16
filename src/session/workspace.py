"""
Process-local analysis workspace (canonical Ground-Insight schema).

Schema preserved
----------------
- DateTime column (datetime64)
- Well columns (numeric groundwater levels)
- Optional rainfall column named exactly ``mm_Rain``
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.data_loading.utils import polars_to_pandas

RAINFALL_COLUMN = "mm_Rain"
DATETIME_COLUMN = "DateTime"


class Workspace:
    """Mutable in-memory store for the active analysis table."""

    def __init__(self) -> None:
        self._wells: Optional[pd.DataFrame] = None
        self._well_columns: List[str] = []
        self._extracted: Optional[pd.DataFrame] = None
        self._extracted_meta: Dict[str, Any] = {}
        self._history: List[str] = []

    # ------------------------------------------------------------------ seeding
    def set_wells(self, data, well_columns: Sequence[str]) -> None:
        """Load groundwater (and any existing mm_Rain) as the base table."""
        frame = _to_pandas(data)
        if DATETIME_COLUMN not in frame.columns:
            raise ValueError(f"Workspace requires a '{DATETIME_COLUMN}' column.")
        frame = frame.copy()
        frame[DATETIME_COLUMN] = pd.to_datetime(frame[DATETIME_COLUMN], errors="coerce")
        frame = frame.dropna(subset=[DATETIME_COLUMN]).sort_values(DATETIME_COLUMN)

        cols = [c for c in well_columns if c in frame.columns and c != RAINFALL_COLUMN]
        keep = [DATETIME_COLUMN] + cols
        if RAINFALL_COLUMN in frame.columns:
            keep.append(RAINFALL_COLUMN)
        self._wells = frame[keep].reset_index(drop=True)
        self._well_columns = list(cols)
        self._note(
            f"Seeded workspace with {len(self._wells)} rows, "
            f"{len(self._well_columns)} wells"
            + (f", {RAINFALL_COLUMN} present" if RAINFALL_COLUMN in self._wells.columns else "")
        )

    # --------------------------------------------------------------- extracted
    def set_extracted(
        self,
        extracted: pd.DataFrame,
        *,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Cache the latest environmental extract (DateTime + one value column)."""
        frame = _to_pandas(extracted).copy()
        if DATETIME_COLUMN not in frame.columns:
            raise ValueError("Extracted frame must include DateTime.")
        value_cols = [c for c in frame.columns if c != DATETIME_COLUMN]
        if len(value_cols) != 1:
            raise ValueError(
                "Extracted frame must have exactly one value column besides DateTime."
            )
        frame[DATETIME_COLUMN] = pd.to_datetime(frame[DATETIME_COLUMN], errors="coerce")
        frame = frame.dropna(subset=[DATETIME_COLUMN]).sort_values(DATETIME_COLUMN)
        self._extracted = frame.reset_index(drop=True)
        self._extracted_meta = dict(meta or {})
        self._extracted_meta["column"] = value_cols[0]
        self._extracted_meta["n"] = int(len(frame))
        self._note(
            f"Cached extract '{value_cols[0]}' ({len(frame)} rows)"
        )

    def publish_extracted(
        self,
        *,
        as_rainfall: bool = False,
        column_name: Optional[str] = None,
        how: str = "outer",
    ) -> pd.DataFrame:
        """
        Merge the cached extract into the wells table.

        as_rainfall=True maps the extract value column to ``mm_Rain``
        (Ground-Insight canonical rainfall name), replacing any previous mm_Rain.
        """
        if self._wells is None:
            raise ValueError("No wells table in workspace — load groundwater first.")
        if self._extracted is None:
            raise ValueError("No extracted series cached — extract from Env Data first.")

        right = self._extracted.copy()
        src_col = [c for c in right.columns if c != DATETIME_COLUMN][0]
        if as_rainfall:
            dest = RAINFALL_COLUMN
        else:
            dest = (column_name or src_col).strip() or src_col
        if dest == DATETIME_COLUMN:
            raise ValueError("Destination column cannot be DateTime.")

        right = right.rename(columns={src_col: dest})
        left = self._wells.copy()
        if dest in left.columns and dest != src_col:
            left = left.drop(columns=[dest])

        merged = (
            pd.merge(left, right, on=DATETIME_COLUMN, how=how)
            .sort_values(DATETIME_COLUMN)
            .reset_index(drop=True)
        )
        self._wells = merged
        if dest != RAINFALL_COLUMN and dest not in self._well_columns:
            # Environmental predictors that are not rainfall stay available but
            # are not treated as groundwater wells.
            pass
        self._note(
            f"Published extract as '{dest}' via {how} merge "
            f"→ {len(merged)} rows, columns={list(merged.columns)}"
        )
        return merged.copy()

    # ----------------------------------------------------------------- getters
    def has_wells(self) -> bool:
        return self._wells is not None and len(self._well_columns) > 0

    def has_extracted(self) -> bool:
        return self._extracted is not None

    def has_rainfall(self) -> bool:
        return self._wells is not None and RAINFALL_COLUMN in self._wells.columns

    def well_columns(self) -> List[str]:
        return list(self._well_columns)

    def analysis_frame(self) -> pd.DataFrame:
        """Current working table for analysis tools."""
        if self._wells is None:
            raise ValueError("Workspace is empty.")
        return self._wells.copy()

    def extracted_frame(self) -> Optional[pd.DataFrame]:
        return None if self._extracted is None else self._extracted.copy()

    def extracted_meta(self) -> Dict[str, Any]:
        return deepcopy(self._extracted_meta)

    def status(self) -> Dict[str, Any]:
        wells_n = 0 if self._wells is None else len(self._wells)
        cols = [] if self._wells is None else list(self._wells.columns)
        return {
            "has_wells": self.has_wells(),
            "n_rows": wells_n,
            "well_columns": self.well_columns(),
            "has_rainfall": self.has_rainfall(),
            "columns": cols,
            "has_extracted": self.has_extracted(),
            "extracted": self.extracted_meta(),
            "history": list(self._history[-8:]),
        }

    def status_text(self) -> str:
        s = self.status()
        if not s["has_wells"]:
            return "Session empty — load groundwater data first."
        rain = f", {RAINFALL_COLUMN}=yes" if s["has_rainfall"] else f", {RAINFALL_COLUMN}=no"
        ext = ""
        if s["has_extracted"]:
            em = s["extracted"]
            ext = f"; cached extract '{em.get('column')}' (n={em.get('n')})"
        return (
            f"Session: {s['n_rows']} rows, {len(s['well_columns'])} wells{rain}{ext}"
        )

    def _note(self, message: str) -> None:
        self._history.append(message)


_WORKSPACE: Optional[Workspace] = None


def get_workspace() -> Workspace:
    """Return the process-global workspace singleton."""
    global _WORKSPACE
    if _WORKSPACE is None:
        _WORKSPACE = Workspace()
    return _WORKSPACE


def reset_workspace() -> Workspace:
    """Replace the singleton (mainly for tests)."""
    global _WORKSPACE
    _WORKSPACE = Workspace()
    return _WORKSPACE


def _to_pandas(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    try:
        import polars as pl

        if isinstance(data, pl.DataFrame):
            return data.to_pandas()
    except Exception:
        pass
    return polars_to_pandas(data)
