"""
Entry point for the Environmental Data Processing Dash app.
"""

from __future__ import annotations

import dash

from .callbacks import register_callbacks
from .layout import create_layout


def run_environmental_dashboard(port: int = 8060, initial_path: str = "") -> None:
    """Launch the dashboard on ``port`` (default 8060)."""
    try:
        from src.utils.dashboard_styles import create_dash_app

        app = create_dash_app(__name__)
        app.layout = create_layout(initial_path=initial_path)
        register_callbacks(app)
        print(f"\nEnvironmental Data Processing dashboard running on http://127.0.0.1:{port}/")
        from src.utils.dashboard_styles import dash_bind_host

        app.run(debug=False, host=dash_bind_host(), port=port)
    except Exception as exc:
        print(f"Error starting Environmental Data Processing application: {exc}")
        raise
