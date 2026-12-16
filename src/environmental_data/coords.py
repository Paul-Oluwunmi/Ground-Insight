"""
Coordinate detection and normalisation for gridded environmental datasets.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .constants import COORD_ALIASES


def list_data_vars(ds) -> List[str]:
    """Return data variable names (not pure coordinates)."""
    return list(ds.data_vars)


def find_coord(ds, role: str) -> Optional[str]:
    """
    Find a coordinate/dimension name for a role: 'time', 'lat', 'lon', 'level'.
    """
    aliases = COORD_ALIASES.get(role, ())
    names = set(ds.coords) | set(ds.dims)
    # Dataset has .variables; DataArray exposes .variable (singular) only.
    if hasattr(ds, "variables"):
        names |= set(ds.variables)
    elif getattr(ds, "name", None):
        names.add(ds.name)
    for alias in aliases:
        if alias in names:
            return alias
    # Case-insensitive fallback
    lower_map = {n.lower(): n for n in names}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def describe_coordinates(ds) -> Dict[str, Optional[str]]:
    """Map canonical roles to detected coordinate names (or None)."""
    return {
        "time": find_coord(ds, "time"),
        "lat": find_coord(ds, "lat"),
        "lon": find_coord(ds, "lon"),
        "level": find_coord(ds, "level"),
    }


def ensure_lon_lat_2d_or_1d(ds, lat_name: Optional[str] = None, lon_name: Optional[str] = None):
    """
    Return (ds, lat_name, lon_name) after basic validation.

    Does not invent coordinates — raises if lat/lon cannot be found.
    """
    lat_name = lat_name or find_coord(ds, "lat")
    lon_name = lon_name or find_coord(ds, "lon")
    if not lat_name or not lon_name:
        raise ValueError(
            "Could not find latitude/longitude coordinates. "
            f"Detected roles: {describe_coordinates(ds)}"
        )
    return ds, lat_name, lon_name


def coordinate_summary(ds) -> List[Dict]:
    """Compact summary rows for UI tables."""
    rows = []
    for name in list(ds.coords):
        coord = ds.coords[name]
        try:
            size = int(coord.size)
        except Exception:
            size = None
        rows.append(
            {
                "name": name,
                "dims": tuple(coord.dims),
                "size": size,
                "dtype": str(coord.dtype),
            }
        )
    return rows
