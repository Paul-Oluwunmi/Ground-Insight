"""
Environmental / gridded data processing for Ground-Insight.

Modular layout
--------------
open_dataset.py   — NetCDF / GRIB → xarray
coords.py         — coordinate detection
transforms.py     — lon wrap, optional NZTM via pyproj
temporal.py       — time alignment / resample
units.py          — explicit unit conversions
interpolate.py    — nearest / linear / IDW / bbox mean
extract.py        — point / bbox / multipoint → Ground-Insight wide DataFrame
inventory.py      — dataset metadata summary
dashboard/        — Dash inspector + extract UI
"""

from .coords import describe_coordinates, list_data_vars
from .extract import (
    extract_bbox_timeseries,
    extract_multipoint_timeseries,
    extract_point_timeseries,
    merge_extracted_with_wells,
)
from .inventory import dataset_inventory
from .open_dataset import close_dataset, detect_format, open_environmental_dataset
from .temporal import align_to_time_index, resample_series, select_time_range
from .transforms import (
    align_query_longitude_to_grid,
    detect_longitude_convention,
    normalize_longitude,
    nztm_to_wgs84,
    validate_lat_lon,
    wgs84_to_nztm,
)
from .units import convert_dataarray, convert_values

__all__ = [
    "open_environmental_dataset",
    "close_dataset",
    "detect_format",
    "describe_coordinates",
    "list_data_vars",
    "dataset_inventory",
    "extract_point_timeseries",
    "extract_bbox_timeseries",
    "extract_multipoint_timeseries",
    "merge_extracted_with_wells",
    "align_to_time_index",
    "resample_series",
    "select_time_range",
    "convert_values",
    "convert_dataarray",
    "normalize_longitude",
    "detect_longitude_convention",
    "align_query_longitude_to_grid",
    "validate_lat_lon",
    "wgs84_to_nztm",
    "nztm_to_wgs84",
]


def run_environmental_data(port: int = 8060, initial_path: str = "") -> None:
    """Launch the Environmental Data Processing dashboard."""
    from src.session import get_workspace

    from .dashboard import run_environmental_dashboard

    print(get_workspace().status_text())
    run_environmental_dashboard(port=port, initial_path=initial_path)
