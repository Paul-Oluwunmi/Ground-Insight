"""
Subplot Callbacks
=================

Dash callbacks for the subplot visualization.
"""

from __future__ import annotations

from dash.dependencies import Input, Output

from .data_processing import resample_data_optimized, to_pandas_frame
from .plotting import create_plot_figure

# Server-side only (not sent to the browser)
_SESSION = {
    "data": None,
    "well_columns": None,
}


def register_callbacks(app, data, well_columns):
    """
    Register all callbacks for the subplot Dash application.
    """
    _SESSION["data"] = to_pandas_frame(data)
    _SESSION["well_columns"] = list(well_columns)

    @app.callback(
        Output("resampled-data", "data"),
        Input("interval-selector", "value"),
    )
    def on_interval_change(interval):
        # Tiny token only — resampled frames live in the Python cache
        return {"interval": interval or "original"}

    def make_callback(plot_index):
        @app.callback(
            Output(f"plot-{plot_index}", "figure"),
            [
                Input(f"well-selector-{plot_index}", "value"),
                Input("interval-selector", "value"),
                Input("resampled-data", "data"),
            ],
        )
        def update_plot(selected_well, interval, _token):
            interval = interval or "original"
            frame = resample_data_optimized(
                _SESSION["data"],
                _SESSION["well_columns"],
                interval,
            )
            return create_plot_figure(selected_well, frame, interval, plot_index)

        return update_plot

    for i in range(4):
        make_callback(i)
