"""
Coordinate transforms and longitude convention helpers.

Keeps Ground-Insight independent of heavy GIS stacks: longitude wrapping is
always available. Optional NZTM ↔ WGS84 uses ``pyproj`` when installed.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np


Number = Union[float, int]
ArrayLike = Union[float, Sequence[float], np.ndarray]


def normalize_longitude(
    lon: ArrayLike,
    *,
    convention: str = "[-180,180]",
) -> np.ndarray:
    """
    Wrap longitudes into ``[-180, 180]`` or ``[0, 360]``.

    convention : '[ -180,180 ]' | '[0,360]' (brackets optional / spaces ignored)
    """
    key = convention.replace(" ", "").lower()
    arr = np.asarray(lon, dtype=float)
    if key in {"[-180,180]", "-180,180", "180"}:
        wrapped = ((arr + 180.0) % 360.0) - 180.0
    elif key in {"[0,360]", "0,360", "360"}:
        wrapped = arr % 360.0
    else:
        raise ValueError("convention must be '[-180,180]' or '[0,360]'")
    return wrapped if wrapped.shape else float(wrapped)


def detect_longitude_convention(lon_values: ArrayLike) -> str:
    """
    Infer grid longitude convention from sample values.

    Returns '[0,360]' if the finite range is mostly non-negative and max > 180,
    otherwise '[-180,180]'.
    """
    vals = np.asarray(lon_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return "[-180,180]"
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax > 180.0 and vmin >= -1e-6:
        return "[0,360]"
    return "[-180,180]"


def align_query_longitude_to_grid(
    query_lon: float,
    grid_lon_values: ArrayLike,
) -> Dict[str, float]:
    """
    Wrap a query longitude into the same convention as the grid.

    Returns dict with keys: query_lon (aligned), grid_convention, original_lon
    """
    original = float(query_lon)
    convention = detect_longitude_convention(grid_lon_values)
    aligned = float(normalize_longitude(original, convention=convention))
    return {
        "original_lon": original,
        "query_lon": aligned,
        "grid_convention": convention,
    }


def validate_lat_lon(lat: float, lon: float) -> Tuple[float, float]:
    """Validate geographic bounds (after optional lon wrap to [-180,180])."""
    lat = float(lat)
    lon = float(normalize_longitude(lon, convention="[-180,180]"))
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude out of range: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude out of range: {lon}")
    return lat, lon


def wgs84_to_nztm(lat: ArrayLike, lon: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert WGS84 lat/lon (degrees) to NZTM2000 easting/northing (metres).

    Requires ``pyproj``. Raises ImportError with an explicit message otherwise.
    """
    try:
        from pyproj import Transformer
    except Exception as exc:
        raise ImportError(
            "NZTM conversion requires the optional 'pyproj' package. "
            "Install pyproj, or use lon/lat extraction without NZTM."
        ) from exc

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:2193", always_xy=True)
    easting, northing = transformer.transform(
        np.asarray(lon, dtype=float),
        np.asarray(lat, dtype=float),
    )
    return np.asarray(easting, dtype=float), np.asarray(northing, dtype=float)


def nztm_to_wgs84(
    easting: ArrayLike, northing: ArrayLike
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert NZTM2000 easting/northing (metres) to WGS84 lon/lat (degrees).

    Returns (lat, lon). Requires ``pyproj``.
    """
    try:
        from pyproj import Transformer
    except Exception as exc:
        raise ImportError(
            "NZTM conversion requires the optional 'pyproj' package."
        ) from exc

    transformer = Transformer.from_crs("EPSG:2193", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(
        np.asarray(easting, dtype=float),
        np.asarray(northing, dtype=float),
    )
    return np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
