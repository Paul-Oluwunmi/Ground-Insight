"""Dash layout: dual-panel hydrograph + summary statistics underneath."""

from __future__ import annotations

from dash import dcc, html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, styles

from .constants import INTERVAL_DISPLAY_NAMES, RAINFALL_COLUMN


def create_layout(series_options, default_series):
    return html.Div(
        [
            # Well selector tucked into the top-right (old Plotly menu corner)
            html.Div(
                [
                    html.Span(
                        "Explore",
                        style={
                            "fontFamily": FONT_FAMILY,
                            "fontSize": "13px",
                            "fontWeight": "bold",
                            "color": COLORS["text_muted"],
                            "marginRight": "10px",
                            "letterSpacing": "0.04em",
                            "textTransform": "uppercase",
                            "whiteSpace": "nowrap",
                        },
                    ),
                    dcc.Dropdown(
                        id="static-series",
                        options=series_options,
                        value=default_series,
                        clearable=False,
                        placeholder="Pick a well…",
                        style={"width": "260px", "fontFamily": FONT_FAMILY},
                    ),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "flex-end",
                    "alignItems": "center",
                    "marginBottom": "4px",
                    "marginRight": "-6px",
                    "position": "relative",
                    "zIndex": 20,
                },
            ),
            dcc.Graph(id="static-plot", style={"marginBottom": "10px"}),
            html.Div(
                [
                    html.H3(
                        "Summary statistics",
                        style={
                            "color": COLORS["text"],
                            "fontFamily": FONT_FAMILY,
                            "marginTop": "10px",
                            "marginBottom": "8px",
                        },
                    ),
                    html.P(
                        "Descriptive statistics for the selected well or rainfall record.",
                        style={
                            "color": COLORS["text_muted"],
                            "fontFamily": FONT_FAMILY,
                            "marginBottom": "12px",
                        },
                    ),
                    html.Div(id="static-stats-table"),
                ],
                style=styles["card"],
            ),
        ],
        style={**styles["container"], "maxWidth": "1700px"},
    )


def interval_dropdown_options(intervals):
    return [
        {"label": INTERVAL_DISPLAY_NAMES.get(key, key), "value": key}
        for key in intervals
    ]


def series_dropdown_options(specs):
    return [{"label": s["label"], "value": s["column"]} for s in specs]


def default_intervals_for_column(column: str):
    from .constants import GW_INTERVAL_ORDER, RAIN_INTERVAL_ORDER

    if column == RAINFALL_COLUMN:
        return list(RAIN_INTERVAL_ORDER)
    return list(GW_INTERVAL_ORDER)
