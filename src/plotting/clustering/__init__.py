"""
Groundwater Clustering Dash app.

Groups sites, years, site–years, months, NZ season–years, or daily records
with scikit-learn methods, PCA maps, cluster year levels, year–month heatmaps, and Excel/CSV export.
"""

from typing import List


def run_clustering_dashboard(
    data,
    well_columns: List[str],
    port: int = 8062,
) -> None:
    """Launch the Groundwater Clustering Dash application."""
    from src.session import get_workspace
    from src.session.resolve import resolve_analysis_data
    from src.utils.dashboard_styles import create_dash_app

    from .callbacks import register_callbacks
    from .data_prep import date_bounds, to_datetime_frame, year_options
    from .layout import create_layout

    try:
        data, well_columns = resolve_analysis_data(data, well_columns)
        print(get_workspace().status_text())

        frame = to_datetime_frame(data)
        date_min, date_max = date_bounds(frame)
        years = year_options(frame)
        has_rainfall = "mm_Rain" in list(getattr(data, "columns", [])) or "mm_Rain" in frame.columns

        app = create_dash_app(__name__)
        app.layout = create_layout(
            well_columns,
            years,
            date_min=date_min,
            date_max=date_max,
            has_rainfall=has_rainfall,
        )
        register_callbacks(app, data, well_columns)

        from src.utils.dashboard_styles import find_available_dash_port, run_dash_app

        port = find_available_dash_port(port)
        print(f"\nGroundwater Clustering running on http://127.0.0.1:{port}/")
        run_dash_app(app, port=port)
    except Exception as exc:
        print(f"Error starting Groundwater Clustering: {exc}")
        raise


__all__ = ["run_clustering_dashboard"]
