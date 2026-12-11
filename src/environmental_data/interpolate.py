"""
Spatial selection / interpolation onto points and regions.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .coords import ensure_lon_lat_2d_or_1d, find_coord
from .transforms import align_query_longitude_to_grid


def extract_nearest_point(
    da,
    lat: float,
    lon: float,
    lat_name: Optional[str] = None,
    lon_name: Optional[str] = None,
    method: str = "nearest",
    *,
    align_longitude: bool = True,
):
    """
    Select the grid cell nearest to (lat, lon).

    For rectilinear 1-D lat/lon coordinates this uses xarray ``.sel``.
    """
    if method != "nearest":
        raise ValueError("extract_nearest_point only supports method='nearest'")
    _, lat_name, lon_name = ensure_lon_lat_2d_or_1d(da, lat_name, lon_name)
    query_lon = float(lon)
    if align_longitude:
        aligned = align_query_longitude_to_grid(query_lon, da[lon_name].values)
        query_lon = aligned["query_lon"]
    return da.sel({lat_name: lat, lon_name: query_lon}, method="nearest")


def interpolate_to_point(
    da,
    lat: float,
    lon: float,
    lat_name: Optional[str] = None,
    lon_name: Optional[str] = None,
    method: str = "linear",
    *,
    align_longitude: bool = True,
):
    """
    Interpolate a DataArray to a point.

    Uses xarray ``.interp`` for rectilinear grids (linear or nearest).
    """
    if method not in {"linear", "nearest"}:
        raise ValueError("interpolate_to_point method must be 'linear' or 'nearest'")
    _, lat_name, lon_name = ensure_lon_lat_2d_or_1d(da, lat_name, lon_name)
    query_lon = float(lon)
    if align_longitude:
        aligned = align_query_longitude_to_grid(query_lon, da[lon_name].values)
        query_lon = aligned["query_lon"]
    return da.interp({lat_name: lat, lon_name: query_lon}, method=method)


def interpolate_idw_point(
    da,
    lat: float,
    lon: float,
    *,
    k: int = 4,
    power: float = 2.0,
    lat_name: Optional[str] = None,
    lon_name: Optional[str] = None,
    align_longitude: bool = True,
):
    """
    Inverse-distance weighting over the ``k`` nearest rectilinear grid nodes.

    Works on 1-D lat/lon grids. Returns an xarray DataArray with non-spatial
    dims preserved (typically time). Pure NumPy spatial weights — no SciPy.
    """
    import xarray as xr

    _, lat_name, lon_name = ensure_lon_lat_2d_or_1d(da, lat_name, lon_name)
    if da[lat_name].ndim != 1 or da[lon_name].ndim != 1:
        raise ValueError("IDW currently supports rectilinear 1-D lat/lon grids only.")

    query_lon = float(lon)
    if align_longitude:
        aligned = align_query_longitude_to_grid(query_lon, da[lon_name].values)
        query_lon = aligned["query_lon"]

    lat_vals = np.asarray(da[lat_name].values, dtype=float)
    lon_vals = np.asarray(da[lon_name].values, dtype=float)
    # Approximate metres-ish scaling for neighbour search (degrees)
    # Relative ranking only — exact ellipsoid distance not required for IDW weights
    # if we use the same metric for weights.
    lat_rad = np.deg2rad(lat)
    dlat = lat_vals - float(lat)
    # Broadcast lon distances
    # Build all node distances
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    dy = (lat_grid - float(lat)) * 111.0  # ~km
    dx = (lon_grid - query_lon) * 111.0 * max(np.cos(lat_rad), 0.2)
    dist = np.sqrt(dx * dx + dy * dy)
    flat = dist.ravel()
    k_eff = int(min(max(k, 1), flat.size))
    nn_idx = np.argpartition(flat, k_eff - 1)[:k_eff]
    nn_dist = flat[nn_idx]
    # Exact hit
    if np.any(nn_dist < 1e-12):
        hit = nn_idx[np.argmin(nn_dist)]
        iy, ix = np.unravel_index(int(hit), dist.shape)
        return da.isel({lat_name: int(iy), lon_name: int(ix)})

    weights = 1.0 / np.power(nn_dist, float(power))
    weights = weights / weights.sum()

    # Weighted sum of neighbour series
    samples = []
    for w, idx in zip(weights, nn_idx):
        iy, ix = np.unravel_index(int(idx), dist.shape)
        samples.append(float(w) * da.isel({lat_name: int(iy), lon_name: int(ix)}))
    out = samples[0]
    for part in samples[1:]:
        out = out + part
    out = out.copy()
    out.name = getattr(da, "name", None)
    out.attrs = dict(getattr(da, "attrs", {}) or {})
    out.attrs["spatial_method"] = f"idw_k{k_eff}_p{power}"
    out.attrs["query_lat"] = float(lat)
    out.attrs["query_lon"] = query_lon
    return out


def extract_bbox_mean(
    da,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    *,
    lat_name: Optional[str] = None,
    lon_name: Optional[str] = None,
    align_longitude: bool = True,
):
    """
    Spatial mean over a latitude/longitude bounding box.

    Longitudes are aligned to the grid convention. Box edges are inclusive via
    xarray slice selection on rectilinear coordinates.
    """
    _, lat_name, lon_name = ensure_lon_lat_2d_or_1d(da, lat_name, lon_name)
    if da[lat_name].ndim != 1 or da[lon_name].ndim != 1:
        raise ValueError("BBox mean currently supports rectilinear 1-D lat/lon grids only.")

    if align_longitude:
        lon_min = align_query_longitude_to_grid(lon_min, da[lon_name].values)["query_lon"]
        lon_max = align_query_longitude_to_grid(lon_max, da[lon_name].values)["query_lon"]

    lat_lo, lat_hi = sorted([float(lat_min), float(lat_max)])
    # Longitude slice must respect grid ordering and possible 0–360 wrap
    lon_vals = np.asarray(da[lon_name].values, dtype=float)
    ascending = bool(lon_vals[0] < lon_vals[-1]) if lon_vals.size > 1 else True
    lon_a, lon_b = float(lon_min), float(lon_max)

    # If box crosses the discontinuity on a 0–360 grid, take the complementary mean
    # only when lon_a > lon_b after alignment (user passed a wrapping box).
    wrapping = lon_a > lon_b
    lat_slice = slice(lat_lo, lat_hi)

    if wrapping:
        if ascending:
            part1 = da.sel({lat_name: lat_slice, lon_name: slice(lon_a, None)})
            part2 = da.sel({lat_name: lat_slice, lon_name: slice(None, lon_b)})
        else:
            part1 = da.sel({lat_name: lat_slice, lon_name: slice(None, lon_a)})
            part2 = da.sel({lat_name: lat_slice, lon_name: slice(lon_b, None)})
        if part1.size == 0 and part2.size == 0:
            raise ValueError("Bounding box selected no grid cells.")
        if part1.size == 0:
            spatial = part2
        elif part2.size == 0:
            spatial = part1
        else:
            spatial = xr_concat_latlon(part1, part2, lat_name, lon_name)
    else:
        lon_lo, lon_hi = sorted([lon_a, lon_b])
        lon_slice = slice(lon_lo, lon_hi) if ascending else slice(lon_hi, lon_lo)
        spatial = da.sel({lat_name: lat_slice, lon_name: lon_slice})

    if spatial.size == 0:
        raise ValueError("Bounding box selected no grid cells.")

    out = spatial.mean(dim=[lat_name, lon_name], skipna=True)
    out.attrs = dict(getattr(da, "attrs", {}) or {})
    out.attrs["spatial_method"] = "bbox_mean"
    out.attrs["bbox"] = {
        "lat_min": lat_lo,
        "lat_max": lat_hi,
        "lon_min": float(lon_min),
        "lon_max": float(lon_max),
    }
    return out


def xr_concat_latlon(a, b, lat_name: str, lon_name: str):
    """Concatenate two spatial subsets along longitude for wrapping boxes."""
    import xarray as xr

    return xr.concat([a, b], dim=lon_name)


def reduce_extra_dims(da, level_name: Optional[str] = None, level_index: int = 0):
    """
    Reduce non-time spatial extras so a point extract yields a 1-D time series.

    If a vertical level exists, selects ``level_index`` (default first level)
    unless the array is already scalar in that dimension.
    """
    level_name = level_name or find_coord(da, "level")
    out = da
    if level_name and level_name in out.dims and out.sizes.get(level_name, 1) > 1:
        out = out.isel({level_name: level_index})
    # Drop remaining singleton dims
    for dim in list(out.dims):
        if out.sizes.get(dim, 1) == 1 and dim != find_coord(out, "time"):
            out = out.isel({dim: 0}, drop=True)
    return out
