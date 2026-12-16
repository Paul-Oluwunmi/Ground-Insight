"""
Constants for environmental / gridded data processing.
"""

# Engines tried (in order) when opening files.
NETCDF_ENGINES = ("netcdf4", "h5netcdf", "scipy")
GRIB_ENGINES = ("cfgrib",)

SUPPORTED_SUFFIXES = {
    ".nc": "netcdf",
    ".nc4": "netcdf",
    ".cdf": "netcdf",
    ".netcdf": "netcdf",
    ".grib": "grib",
    ".grib2": "grib",
    ".grb": "grib",
    ".grb2": "grib",
}

# Common coordinate name aliases → canonical role.
COORD_ALIASES = {
    "time": ("time", "Time", "TIME", "t", "valid_time", "forecast_time", "datetime"),
    "lat": ("lat", "latitude", "Latitude", "LAT", "y", "Y", "nav_lat"),
    "lon": ("lon", "longitude", "Longitude", "LON", "x", "X", "nav_lon"),
    "level": ("level", "lev", "plev", "pressure", "height", "z", "depth"),
}

# Explicit unit conversions: (from_unit, to_unit) → multiply factor and/or offset.
# Applied as: out = value * factor + offset
UNIT_CONVERSIONS = {
    ("mm", "m"): (0.001, 0.0),
    ("m", "mm"): (1000.0, 0.0),
    ("cm", "m"): (0.01, 0.0),
    ("m", "cm"): (100.0, 0.0),
    ("k", "c"): (1.0, -273.15),
    ("c", "k"): (1.0, 273.15),
    ("pa", "hpa"): (0.01, 0.0),
    ("hpa", "pa"): (100.0, 0.0),
    ("kg m-2 s-1", "mm/day"): (86400.0, 0.0),  # approx for liquid water flux
}

DEFAULT_TIME_NAME = "time"
DEFAULT_LAT_NAME = "lat"
DEFAULT_LON_NAME = "lon"
