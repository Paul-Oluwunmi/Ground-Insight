"""
Interactive Mann-Kendall Dash app (on-screen tables for modest well counts).

For large multi-file batch CSV exports, use the Batch Mann-Kendall menu option.
"""

from typing import List, Optional


def run_interactive_mann_kendall(
    data,
    well_columns: List[str],
    mapping_dict: Optional[dict] = None,
    port: int = 8060,
) -> None:
    """Launch the Interactive Mann-Kendall Dash application."""
    from src.session import get_workspace
    from src.session.resolve import resolve_analysis_data
    from src.utils.dashboard_styles import create_dash_app

    from .callbacks import register_callbacks
    from .layout import create_layout

    try:
        data, well_columns = resolve_analysis_data(data, well_columns)
        print(get_workspace().status_text())

        app = create_dash_app(__name__)
        app.layout = create_layout(well_columns)
        register_callbacks(app, data, well_columns, mapping_dict=mapping_dict)

        from src.utils.dashboard_styles import find_available_dash_port, run_dash_app

        port = find_available_dash_port(port)
        print(f"\nInteractive Mann-Kendall running on http://127.0.0.1:{port}/")
        print(
            "Tip: use Batch Mann-Kendall from the main menu for large multi-file runs."
        )
        run_dash_app(app, port=port)
    except Exception as exc:
        print(f"Error starting Interactive Mann-Kendall: {exc}")
        raise


__all__ = ["run_interactive_mann_kendall"]
