"""
Callbacks for Drought Indices dashboard.
"""

import pandas as pd
from dash import Input, Output, State, html, no_update

from .compute import (
    compute_index,
    extract_drought_events,
    monthly_index_matrix,
)
from .constants import EVENT_MIN_DURATION_MONTHS, EVENT_THRESHOLD
from .plotting import (
    create_events_table,
    create_heatmap_figure,
    create_index_figure,
    create_summary_table,
)


def register_callbacks(app, data, well_columns):
    """Register drought-index callbacks."""
    has_rainfall = hasattr(data, "columns") and "mm_Rain" in list(data.columns)

    @app.callback(
        [
            Output("drought-plot", "figure"),
            Output("drought-heatmap", "figure"),
            Output("drought-summary", "children"),
            Output("drought-events", "children"),
            Output("drought-status", "children"),
        ],
        Input("drought-compute-button", "n_clicks"),
        State("drought-index-type", "value"),
        State("drought-well", "value"),
        State("drought-timescale", "value"),
        State("drought-spi-dist", "value"),
        State("drought-ref-mode", "value"),
        State("drought-show-seasons", "value"),
        prevent_initial_call=True,
    )
    def compute_and_plot(
        n_clicks, index_type, well, timescale, dist_name, ref_mode, show_seasons
    ):
        if not n_clicks:
            return no_update, no_update, no_update, no_update, no_update

        index_type = (index_type or "SGI").upper()
        rain_indices = {"SPI", "RAI", "MRAI"}
        if index_type in rain_indices and not has_rainfall:
            msg = (
                f"{index_type} needs rainfall (mm_Rain). "
                "Load rainfall in the notebook settings, or choose SGI."
            )
            empty = create_index_figure(
                pd.Series(dtype=float), title=f"{index_type} unavailable", show_seasons=False
            )
            empty.update_layout(
                annotations=[
                    dict(
                        text=msg,
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color="#c0392b", size=14),
                    )
                ]
            )
            heat = create_heatmap_figure(pd.DataFrame(), title="Monthly heatmap")
            return (
                empty,
                heat,
                html.Div(),
                html.Div(),
                html.Span(msg, style={"color": "#c0392b", "fontWeight": "bold"}),
            )

        try:
            index, summary = compute_index(
                data,
                index_type=index_type,
                well=well,
                timescale_months=int(timescale or 1),
                dist_name=dist_name or "gamma",
                ref_mode=ref_mode or "full",
            )
            title = (
                f"{summary['index_type']}{summary['timescale_months']} — {summary['source']}"
            )
            fig = create_index_figure(
                index,
                title=title,
                show_seasons=(show_seasons == "yes"),
            )
            matrix = monthly_index_matrix(index)
            heat = create_heatmap_figure(
                matrix, title=f"Monthly {summary['index_type']} heatmap"
            )
            table = create_summary_table(summary)
            events = extract_drought_events(
                index,
                threshold=EVENT_THRESHOLD,
                min_duration_months=EVENT_MIN_DURATION_MONTHS,
            )
            events_table = create_events_table(events)
            status = html.Span(
                f"Computed {summary['index_type']} on {summary['n']} months "
                f"({summary.get('n_events_le_minus1', 0)} drought events).",
                style={"color": "#27ae60", "fontWeight": "bold"},
            )
            return fig, heat, table, events_table, status
        except Exception as exc:
            empty = create_index_figure(
                pd.Series(dtype=float),
                title="Drought index unavailable",
                show_seasons=False,
            )
            empty.update_layout(
                annotations=[
                    dict(
                        text=str(exc),
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color="#c0392b", size=14),
                    )
                ]
            )
            heat = create_heatmap_figure(pd.DataFrame(), title="Monthly heatmap")
            status = html.Span(str(exc), style={"color": "#c0392b", "fontWeight": "bold"})
            return empty, heat, html.Div(), html.Div(), status
