"""
Groundwater Forecasting module for Ground-Insight.

Package layout
--------------
constants.py            — lengths, lag windows, interval quantiles
data_prep.py            — daily series and hold-out splits
baselines.py            — persistence, seasonal-naive
ar_model.py             — AR(1) + optional rainfall
sarimax_model.py        — seasonal ARX (SARIMAX-style, LAPACK-free)
random_forest_model.py  — lag-feature Random Forest
boosting.py             — gradient boosting (recursive + direct multistep)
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
        has_rainfall = "mm_Rain" in list(data.columns)
        from src.session import get_workspace

        print(get_workspace().status_text())

        from src.utils.dashboard_styles import create_dash_app

        app = create_dash_app(__name__)
        app.layout = create_layout(well_columns, has_rainfall=has_rainfall)
        register_callbacks(app, data, well_columns)

        print(f"\nGroundwater Forecasting dashboard running on http://127.0.0.1:{port}/")
        app.run(debug=False, port=port)
    except Exception as e:
        print(f"Error starting Forecasting application: {e}")
        raise
