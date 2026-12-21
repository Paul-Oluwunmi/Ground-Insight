"""
Drought Indices module (SPI / SGI / RAI / MRAI) for Ground-Insight.

Package layout
--------------
constants.py   — thresholds, timescales, SPI distributions
data_prep.py   — pandas conversion, monthly rainfall/level series
indices.py     — SPI / SGI / RAI / MRAI computation
events.py      — drought-event detection and monthly matrix
compute.py     — dispatcher facade used by callbacks
figures.py / tables.py / plotting.py — Dash visuals
layout.py / callbacks.py / guides.py / styles.py — UI
"""

from typing import List

import dash


def run_drought_indices(data, well_columns: List[str], port: int = 8058) -> None:
    """
    Launch the Drought Indices Dash application.

    Parameters
    ----------
    data : pandas.DataFrame or polars.DataFrame
        Groundwater data with DateTime and well columns; mm_Rain optional for SPI.
    well_columns : list of str
        Well column names.
    port : int
        Dash server port (default 8058).
    """
    from src.session import get_workspace
    from src.session.resolve import resolve_analysis_data

    from .callbacks import register_callbacks
    from .layout import create_layout

    try:
        data, well_columns = resolve_analysis_data(data, well_columns)
        has_rainfall = "mm_Rain" in list(data.columns)
        print(get_workspace().status_text())

        from src.utils.dashboard_styles import create_dash_app

        app = create_dash_app(__name__)
        app.layout = create_layout(well_columns, has_rainfall=has_rainfall)
        register_callbacks(app, data, well_columns)

        from src.utils.dashboard_styles import find_available_dash_port, run_dash_app

        port = find_available_dash_port(port)
        print(f"\nDrought Indices dashboard running on http://127.0.0.1:{port}/")
        run_dash_app(app, port=port)
    except Exception as e:
        print(f"Error starting Drought Indices application: {e}")
        raise
