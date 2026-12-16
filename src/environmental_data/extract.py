"""
Extract point / region time series into Ground-Insight wide tables.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from .coords import find_coord
from .interpolate import (
    extract_bbox_mean,
    extract_nearest_point,
    interpolate_idw_point,
    interpolate_to_point,
    reduce_extra_dims,
)
from .temporal import resample_series
from .units import convert_values


def dataarray_to_series(da, time_name: Optional[str] = None) -> pd.Series:
    """Convert a 1-D (or squeezable) DataArray to a pandas Series indexed by time."""
    time_name = time_name or find_coord(da, "time")
    squeezed = da.squeeze(drop=True)
    if time_name and time_name in squeezed.dims and squeezed.ndim > 1:
        raise ValueError(
            f"DataArray still has non-time dimensions {squeezed.dims}; "
            "reduce levels/spatial dims before conversion."
        )
    series = squeezed.to_series()
    if isinstance(series.index, pd.MultiIndex):
        if time_name and time_name in series.index.names:
            series = series.droplevel([n for n in series.index.names if n != time_name])
        else:
            series = series.reset_index(drop=True)
            return series
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    series.name = getattr(da, "name", None) or "value"
    return series.astype(float)


def _series_to_frame(
    series: pd.Series,
    *,
    column_name: str,
    attrs: Dict,
) -> pd.DataFrame:
    frame = pd.DataFrame({"DateTime": series.index, column_name: series.values})
    for key, value in attrs.items():
        frame.attrs[key] = value
    return frame


def extract_point_timeseries(
    ds,
    variable: str,
    lat: float,
    lon: float,
    method: str = "nearest",
    level_index: int = 0,
    resample_freq: Optional[str] = None,
    resample_how: str = "mean",
    convert_to_unit: Optional[str] = None,
    column_name: Optional[str] = None,
    idw_k: int = 4,
    idw_power: float = 2.0,
) -> pd.DataFrame:
    """
    Extract a point time series and return a Ground-Insight-style wide frame:

        DateTime | <column_name>

    method : 'nearest' | 'linear' | 'idw'
    """
    if variable not in ds:
        raise ValueError(f"Variable '{variable}' not in dataset. Available: {list(ds.data_vars)}")

    da = reduce_extra_dims(ds[variable], level_index=level_index)

    if method == "nearest":
        point = extract_nearest_point(da, lat=lat, lon=lon)
    elif method == "linear":
        point = interpolate_to_point(da, lat=lat, lon=lon, method="linear")
    elif method == "idw":
        point = interpolate_idw_point(da, lat=lat, lon=lon, k=idw_k, power=idw_power)
    else:
        raise ValueError("method must be 'nearest', 'linear', or 'idw'")

    series = dataarray_to_series(point)
    if resample_freq:
        series = resample_series(series, freq=resample_freq, how=resample_how)

    src_unit = da.attrs.get("units") or da.attrs.get("unit")
    if convert_to_unit:
        if not src_unit:
            raise ValueError(
                "Cannot convert units: source DataArray has no units attribute. "
                "Set convert_to_unit=None or add units on the variable."
            )
        series = convert_values(series, src_unit, convert_to_unit)

    col = column_name or variable
    return _series_to_frame(
        series,
        column_name=col,
        attrs={
            "source_variable": variable,
            "extract_lat": lat,
            "extract_lon": lon,
            "extract_method": method,
            "units": convert_to_unit or src_unit,
            "extract_mode": "point",
        },
    )


def extract_bbox_timeseries(
    ds,
    variable: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    level_index: int = 0,
    resample_freq: Optional[str] = None,
    resample_how: str = "mean",
    convert_to_unit: Optional[str] = None,
    column_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Spatial-mean time series over a lat/lon bounding box.

    Returns DateTime | column_name.
    """
    if variable not in ds:
        raise ValueError(f"Variable '{variable}' not in dataset. Available: {list(ds.data_vars)}")

    da = reduce_extra_dims(ds[variable], level_index=level_index)
    region = extract_bbox_mean(
        da,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )
    series = dataarray_to_series(region)
    if resample_freq:
        series = resample_series(series, freq=resample_freq, how=resample_how)

    src_unit = da.attrs.get("units") or da.attrs.get("unit")
    if convert_to_unit:
        if not src_unit:
            raise ValueError(
                "Cannot convert units: source DataArray has no units attribute."
            )
        series = convert_values(series, src_unit, convert_to_unit)

    col = column_name or f"{variable}_bbox"
    return _series_to_frame(
        series,
        column_name=col,
        attrs={
            "source_variable": variable,
            "extract_method": "bbox_mean",
            "extract_mode": "bbox",
            "bbox": {
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            },
            "units": convert_to_unit or src_unit,
        },
    )


def extract_multipoint_timeseries(
    ds,
    variable: str,
    points: Sequence[Tuple[str, float, float]],
    method: str = "nearest",
    level_index: int = 0,
    resample_freq: Optional[str] = None,
    resample_how: str = "mean",
    convert_to_unit: Optional[str] = None,
    idw_k: int = 4,
    idw_power: float = 2.0,
) -> pd.DataFrame:
    """
    Extract several named points into one wide table:

        DateTime | point_a | point_b | ...

    points: sequence of (column_name, lat, lon)
    """
    if not points:
        raise ValueError("points must contain at least one (name, lat, lon) tuple")

    frames = []
    for name, lat, lon in points:
        frame = extract_point_timeseries(
            ds,
            variable=variable,
            lat=lat,
            lon=lon,
            method=method,
            level_index=level_index,
            resample_freq=resample_freq,
            resample_how=resample_how,
            convert_to_unit=convert_to_unit,
            column_name=name,
            idw_k=idw_k,
            idw_power=idw_power,
        )
        frames.append(frame)

    out = frames[0]
    for frame in frames[1:]:
        out = pd.merge(out, frame, on="DateTime", how="outer")
    out = out.sort_values("DateTime").reset_index(drop=True)
    out.attrs["extract_mode"] = "multipoint"
    out.attrs["source_variable"] = variable
    out.attrs["extract_method"] = method
    out.attrs["points"] = [
        {"name": n, "lat": la, "lon": lo} for n, la, lo in points
    ]
    return out


def merge_extracted_with_wells(
    wells_df: pd.DataFrame,
    extracted: pd.DataFrame,
    how: str = "outer",
) -> pd.DataFrame:
    """
    Merge an extracted environmental series onto an existing DateTime-indexed
    groundwater table (Ground-Insight wide format).
    """
    left = wells_df.copy()
    right = extracted.copy()
    left["DateTime"] = pd.to_datetime(left["DateTime"])
    right["DateTime"] = pd.to_datetime(right["DateTime"])
    return pd.merge(left, right, on="DateTime", how=how).sort_values("DateTime")
