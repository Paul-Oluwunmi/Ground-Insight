"""
Static Plots Module
===================

Interactive hydrograph (dual-panel) with summary statistics underneath.
"""

from typing import List

from .plotting import plot_interactive_hydrograph


def run_static_plots(data, well_columns: List[str], port: int = 8051) -> None:
    """Launch hydrograph Dash app: dual-panel plot + stats table below."""
    from src.utils.dashboard_styles import create_dash_app, dash_bind_host

    from .callbacks import register_callbacks
    from .data_processing import preprocess_data_for_speed, series_plot_specs
    from .layout import create_layout, series_dropdown_options

    data = preprocess_data_for_speed(data)
    specs = series_plot_specs(data, well_columns)
    if not specs:
        raise ValueError("No plottable series found for static hydrograph")

    series_opts = series_dropdown_options(specs)
    default_series = specs[0]["column"]

    app = create_dash_app(__name__)
    app.layout = create_layout(series_opts, default_series)
    register_callbacks(app, data, well_columns)

    print(f"\nInteractive Hydrograph dashboard running on http://127.0.0.1:{port}/")
    for try_port in range(port, port + 20):
        try:
            app.run(host=dash_bind_host(), port=try_port, debug=False, use_reloader=False)
            break
        except OSError:
            print(f"Port {try_port} in use, trying next...")
            if try_port == port + 19:
                raise


__all__ = ["plot_interactive_hydrograph", "run_static_plots"]
