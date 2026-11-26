"""
Data format detection functions.
"""

import logging
import polars as pl


def _first_column_looks_like_datetime(data):
    """
    Return True if the first column's values look like datetimes.

    Uses Polars only (no to_pandas / PyArrow) so detection works even when
    PyArrow DLLs fail to load in some IDE Jupyter kernels.
    """
    if len(data.columns) < 2:
        return False

    first_col = data.columns[0]
    dtype = data[first_col].dtype

    # Already a date/datetime type
    if dtype in (pl.Date, pl.Datetime) or str(dtype).startswith("Datetime"):
        return True

    sample = data.get_column(first_col).drop_nulls().head(5)
    if len(sample) == 0:
        return False

    # Ensure we parse as strings
    if sample.dtype != pl.String and sample.dtype != pl.Utf8:
        try:
            sample = sample.cast(pl.String)
        except Exception:
            return False

    try:
        # Prefer inference; also try common explicit formats used in this project
        candidates = [sample.str.to_datetime(strict=False)]
        for fmt in (
            "%d/%m/%Y %H:%M",
            "%d/%m/%Y %H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%d/%m/%Y",
            "%Y-%m-%d",
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y",
        ):
            try:
                candidates.append(sample.str.to_datetime(format=fmt, strict=False))
            except Exception:
                continue

        for parsed in candidates:
            valid_ratio = parsed.is_not_null().sum() / max(len(parsed), 1)
            if valid_ratio >= 0.8:
                return True
    except Exception as e:
        logging.debug(f"Error checking first column for datetime: {e}")

    return False


def detect_data_format(data):
    """
    Automatically detect the data format based on column structure.
    
    Parameters:
    -----------
    data : polars.DataFrame
        Input data to analyze
        
    Returns:
    --------
    str
        Format type: 'indexed', 'long', 'wide', or 'unknown'
    """
    columns = [col.lower() for col in data.columns]
    
    # Check for indexed format (SiteName, Time, Value columns)
    if ('index' in columns and 'sitename' in columns and 
        'measurementname' in columns and 'time' in columns and 'value' in columns):
        return 'indexed'
    
    # Check for long format (name/wellno/well + level/value columns)
    elif (('name' in columns or 'wellno' in columns or 'well' in columns) and 
          ('level' in columns or 'value' in columns)):
        return 'long'
    
    # Check for single well long format (datetime + value/level)
    elif (len(data.columns) == 2 and 
          any(col.lower() in ['datetime', 'date', 'time', 'timestamp'] for col in data.columns) and 
          any(col.lower() in ['value', 'level'] for col in data.columns)):
        return 'long'
    
    # Check for wide format (datetime column + multiple data columns)
    elif len(data.columns) >= 2 and any(col.lower() in ['datetime', 'date', 'time', 'timestamp'] for col in data.columns):
        return 'wide'
    
    # Wide format where the first header is a well name but values are datetimes
    elif _first_column_looks_like_datetime(data):
        return 'wide'
    
    else:
        return 'unknown'
