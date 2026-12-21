"""
Standalone Anomaly Detection tool for Ground-Insight.
"""

from typing import List

import dash


def run_anomaly_detection(data, well_columns: List[str], port: int = 8061) -> None:
    """Launch the Anomaly Detection Dash application."""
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
        print(f"\nAnomaly Detection dashboard running on http://127.0.0.1:{port}/")
        run_dash_app(app, port=port)
    except Exception as exc:
        print(f"Error starting Anomaly Detection application: {exc}")
        raise
