"""
Groundwater Forecasting module for Ground-Insight.

Package layout
--------------
constants.py            — lengths, lag windows, interval quantiles
data_prep.py            — daily series and hold-out splits
baselines.py            — persistence, seasonal-naive
ar_model.py             — AR(1) + optional rainfall
sarimax_model.py        — seasonal ARIMA + rainfall (statsmodels)
random_forest_model.py  — lag-feature Random Forest
registry.py             — model id → callable map
evaluation.py           — hold-out, residual intervals, rolling-origin
models.py               — public facade used by callbacks
metrics.py              — MAE/RMSE/bias/NSE/KGE (unchanged point scores)
probabilistic.py        — CRPS/Brier/reliability/lead-skill wiring
export_verification.py  — CSV / figure JSON export
figures.py / tables.py / plotting.py — Dash visuals
layout.py / callbacks.py / guides.py / styles.py — UI

Shared maths live in ``src/verification`` (reusable outside this UI).
"""

from typing import List

import dash


def _rainfall_candidates(data, well_columns):
    """
    Columns that could hold rainfall, and the one to pre-select.

    Candidates are numeric columns that are neither the date nor a well. The
    pre-selected column is the default name if present, otherwise the first
    column whose name mentions rain or precipitation, otherwise none.
    """
    import pandas as pd

    from .constants import DEFAULT_RAINFALL_COLUMN, RAINFALL_NAME_HINTS
    from .data_prep import to_pandas_frame

    frame = to_pandas_frame(data)
    wells = set(well_columns)
    candidates = [
        c
        for c in frame.columns
        if c != "DateTime" and c not in wells and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if DEFAULT_RAINFALL_COLUMN in candidates:
        return candidates, DEFAULT_RAINFALL_COLUMN
    for c in candidates:
        if any(h in str(c).lower() for h in RAINFALL_NAME_HINTS):
            return candidates, c
    return candidates, None


def run_forecasting(data, well_columns: List[str], port: int = 8059) -> None:
    """
    Launch the Groundwater Forecasting Dash application.

    Parameters
    ----------
    data : pandas.DataFrame or polars.DataFrame
        Groundwater data with DateTime and well columns; mm_Rain optional.
    well_columns : list of str
        Well column names.
    port : int
        Dash server port (default 8059).
    """
    from src.session.resolve import resolve_analysis_data

    from .callbacks import register_callbacks
    from .layout import create_layout

    try:
        data, well_columns = resolve_analysis_data(data, well_columns)
        rain_columns, default_rain = _rainfall_candidates(data, well_columns)
        has_rainfall = default_rain is not None
        from .data_prep import to_pandas_frame

        dates = to_pandas_frame(data)["DateTime"]
        date_min, date_max = dates.min().date().isoformat(), dates.max().date().isoformat()
        from src.session import get_workspace

        print(get_workspace().status_text())

        from src.utils.dashboard_styles import create_dash_app

        app = create_dash_app(__name__)
        app.layout = create_layout(
            well_columns,
            has_rainfall=has_rainfall,
            rain_columns=rain_columns,
            default_rain_column=default_rain,
            date_min=date_min,
            date_max=date_max,
        )
        register_callbacks(app, data, well_columns)

        from src.utils.dashboard_styles import find_available_dash_port, run_dash_app

        port = find_available_dash_port(port)
        print(f"\nGroundwater Forecasting dashboard running on http://127.0.0.1:{port}/")
        run_dash_app(app, port=port)
    except Exception as e:
        print(f"Error starting Forecasting application: {e}")
        raise
