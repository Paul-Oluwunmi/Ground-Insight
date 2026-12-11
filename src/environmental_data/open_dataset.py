"""
Open NetCDF / GRIB files as xarray datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from .constants import GRIB_ENGINES, NETCDF_ENGINES, SUPPORTED_SUFFIXES


def _require_xarray():
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "xarray is required for environmental data processing. "
            "Install with: pip install xarray netCDF4"
        ) from exc
    return xr


def detect_format(path: Union[str, Path]) -> str:
    """Return 'netcdf', 'grib', or raise for unknown suffix."""
    suffix = Path(path).suffix.lower()
    kind = SUPPORTED_SUFFIXES.get(suffix)
    if not kind:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {sorted(set(SUPPORTED_SUFFIXES.keys()))}"
        )
    return kind


def open_environmental_dataset(
    path: Union[str, Path],
    engine: Optional[str] = None,
    chunks: Optional[Union[str, Dict[str, Any]]] = None,
    **open_kwargs,
):
    """
    Open a NetCDF or GRIB file as an ``xarray.Dataset``.

    Parameters
    ----------
    path : str or Path
        File path.
    engine : str, optional
        Force an xarray engine (e.g. 'netcdf4', 'cfgrib'). If omitted, engines
        are tried in a documented order for that format.
    chunks : optional
        Passed to ``xarray.open_dataset`` for lazy/dask loading when available.
    """
    xr = _require_xarray()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    kind = detect_format(path)
    engines = [engine] if engine else (
        list(NETCDF_ENGINES) if kind == "netcdf" else list(GRIB_ENGINES)
    )

    errors = []
    for eng in engines:
        if eng is None:
            continue
        try:
            kwargs = dict(open_kwargs)
            if chunks is not None:
                kwargs["chunks"] = chunks
            ds = xr.open_dataset(path, engine=eng, **kwargs)
            ds.attrs["_ground_insight_source"] = str(path.resolve())
            ds.attrs["_ground_insight_format"] = kind
            ds.attrs["_ground_insight_engine"] = eng
            return ds
        except ImportError as exc:
            errors.append(f"{eng}: missing dependency ({exc})")
        except Exception as exc:
            errors.append(f"{eng}: {exc}")

    if kind == "grib":
        hint = (
            " GRIB support needs cfgrib and a working eccodes install "
            "(pip install cfgrib; system eccodes may also be required)."
        )
    else:
        hint = " For NetCDF try: pip install xarray netCDF4"
    raise RuntimeError(
        f"Could not open {path} as {kind}. Tried engines {engines}. "
        f"Errors: {'; '.join(errors)}.{hint}"
    )


def close_dataset(ds) -> None:
    """Close an xarray dataset if it has a close method."""
    if ds is not None and hasattr(ds, "close"):
        ds.close()
