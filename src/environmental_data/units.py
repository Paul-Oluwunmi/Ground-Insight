"""
Explicit unit conversion helpers for environmental variables.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from .constants import UNIT_CONVERSIONS


def normalise_unit_label(unit: Optional[str]) -> str:
    if unit is None:
        return ""
    return str(unit).strip().lower().replace("°", "").replace("deg", "")


def conversion_factor(
    from_unit: str, to_unit: str
) -> Tuple[float, float]:
    """Return (factor, offset) such that out = value * factor + offset."""
    key = (normalise_unit_label(from_unit), normalise_unit_label(to_unit))
    if key[0] == key[1]:
        return 1.0, 0.0
    if key not in UNIT_CONVERSIONS:
        raise ValueError(
            f"No conversion registered for {from_unit!r} → {to_unit!r}. "
            f"Known pairs: {sorted(UNIT_CONVERSIONS)}"
        )
    return UNIT_CONVERSIONS[key]


def convert_values(
    values: Union[np.ndarray, pd.Series, float],
    from_unit: str,
    to_unit: str,
):
    """Apply a registered unit conversion."""
    factor, offset = conversion_factor(from_unit, to_unit)
    if isinstance(values, pd.Series):
        return values.astype(float) * factor + offset
    arr = np.asarray(values, dtype=float)
    return arr * factor + offset


def convert_dataarray(da, to_unit: str, from_unit: Optional[str] = None):
    """
    Convert an xarray DataArray using attrs['units'] unless from_unit is given.
    Updates attrs['units'] on the returned array.
    """
    src = from_unit or da.attrs.get("units") or da.attrs.get("unit")
    if not src:
        raise ValueError(
            "Source unit unknown. Pass from_unit=... or set DataArray attrs['units']."
        )
    factor, offset = conversion_factor(src, to_unit)
    out = da.astype(float) * factor + offset
    out.attrs = dict(da.attrs)
    out.attrs["units"] = to_unit
    out.attrs["units_converted_from"] = str(src)
    return out
