"""
Layout for Anomaly Detection dashboard.

Upper/lower threshold methods (Z-Score ±2σ, Modified Z), Rate-of-Change jumps,
Pettitt change-point, and pickable flagged points.
"""

from dash import dcc, html

from .constants import CORE_METHODS
from .guides import create_anomaly_guide
from .styles import styles


def create_layout(well_columns, has_rainfall: bool):
    series_options = [{"label": w, "value": w} for w in well_columns]
    if has_rainfall:
        series_options.append({"label": "Rainfall (mm_Rain)", "value": "mm_Rain"})

    method_options = [
        {"label": "Z-Score (±2.0σ upper/lower)", "value": "Z-Score"},
        {"label": "Modified Z-Score (MAD)", "value": "Modified Z-Score"},
        {"label": "Rate-of-Change (jumps)", "value": "Rate-of-Change"},
    ]

    return html.Div(
        [
            html.H1("Anomaly Detection", style=styles["title"]),
            create_anomaly_guide(),
            dcc.Store(id="anomaly-events-store", data=[]),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Series", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="anomaly-series",
                                        options=series_options,
                                        value=well_columns[0] if well_columns else None,
                                        clearable=False,
                                        searchable=True,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Anomaly methods",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="anomaly-methods",
                                        options=method_options,
                                        value=list(CORE_METHODS),
                                        multi=True,
                                    ),
                                ],
                                style={"flex": "2", "minWidth": "280px"},
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Sampling frequency",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="anomaly-sample-freq",
                                        options=[
                                            {"label": "Daily mean", "value": "D"},
                                            {"label": "Raw (as loaded)", "value": "raw"},
                                            {"label": "Weekly mean", "value": "W"},
                                            {"label": "Monthly mean", "value": "ME"},
                                        ],
                                        value="D",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.Div(
                        [
                            html.Button(
                                "Run Anomaly Detection",
                                id="anomaly-run-button",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    html.Div(id="anomaly-status", style={"textAlign": "center"}),
                    dcc.Loading(
                        children=html.Div(
                            [
                                dcc.Graph(
                                    id="anomaly-plot",
                                    config={"displayModeBar": True},
                                ),
                                html.Div(id="anomaly-summary", style={"marginTop": "16px"}),
                                html.Div(id="anomaly-events", style={"marginTop": "8px"}),
                                html.H4(
                                    "Pick anomaly points",
                                    style={**styles.get("section_heading", {}), "marginTop": "20px"},
                                ),
                                html.P(
                                    "Tick flagged points here, or drag a box on the plot.",
                                    style={"color": "#7f8c8d", "fontSize": "13px"},
                                ),
                                dcc.Checklist(
                                    id="anomaly-pick-checklist",
                                    options=[],
                                    value=[],
                                    style={
                                        "maxHeight": "220px",
                                        "overflowY": "auto",
                                        "border": "1px solid #dee2e6",
                                        "padding": "10px",
                                        "backgroundColor": "#f8f9fa",
                                    },
                                    labelStyle={"display": "block", "marginBottom": "6px"},
                                ),
                                html.Div(id="anomaly-picked-summary", style={"marginTop": "12px"}),
                                html.Hr(style={"margin": "24px 0", "borderColor": "#dee2e6"}),
                                dcc.Graph(id="anomaly-changepoint-plot"),
                                html.Div(
                                    id="anomaly-changepoint-summary",
                                    style={"marginTop": "12px"},
                                ),
                            ]
                        )
                    ),
                ],
                style=styles["card"],
            ),
        ],
        style=styles["container"],
    )
