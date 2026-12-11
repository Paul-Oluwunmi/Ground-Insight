"""
Dataset inventory / metadata summaries for UI and diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .coords import coordinate_summary, describe_coordinates, list_data_vars


def dataset_inventory(ds) -> Dict[str, Any]:
    """Structured summary of an opened environmental dataset."""
    vars_rows: List[Dict] = []
    for name in list_data_vars(ds):
        da = ds[name]
        vars_rows.append(
            {
                "name": name,
                "dims": tuple(da.dims),
                "shape": tuple(int(da.sizes[d]) for d in da.dims),
                "dtype": str(da.dtype),
                "units": da.attrs.get("units") or da.attrs.get("unit") or "",
                "long_name": da.attrs.get("long_name") or da.attrs.get("standard_name") or "",
            }
        )

    return {
        "source": ds.attrs.get("_ground_insight_source", ""),
        "format": ds.attrs.get("_ground_insight_format", ""),
        "engine": ds.attrs.get("_ground_insight_engine", ""),
        "dims": {k: int(v) for k, v in ds.sizes.items()},
        "coordinates": describe_coordinates(ds),
        "coord_details": coordinate_summary(ds),
        "variables": vars_rows,
        "global_attrs": {
            k: str(v)
            for k, v in ds.attrs.items()
            if not str(k).startswith("_ground_insight")
        },
    }
