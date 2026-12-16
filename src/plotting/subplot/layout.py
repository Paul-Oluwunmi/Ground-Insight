"""
Subplot Layout
==============

Dash layout — suite styles, same interval ladder as static interactive.
"""

from dash import dcc, html

from src.plotting.static_plots.constants import INTERVAL_DISPLAY_NAMES
from src.utils.dashboard_styles import styles

from .data_processing import series_options


def create_layout(well_columns, data=None):
    """
    Create the Dash layout for the subplot application.
    """
    if data is not None:
        options = series_options(data, well_columns)
    else:
        options = [{"label": w, "value": w} for w in well_columns]

    interval_options = [
        {"label": INTERVAL_DISPLAY_NAMES[k], "value": k}
        for k in [
            "original",
            "hourly",
            "daily",
            "monthly",
            "3-monthly",
            "6-monthly",
            "yearly",
        ]
    ]

    return html.Div(
        [
            html.H1("Interactive Well Plots", style=styles["title"]),
            html.Div(
                [
                    html.Label("Time interval", style=styles["dropdown_label"]),
                    dcc.RadioItems(
                        id="interval-selector",
                        options=interval_options,
                        value="daily",
                        inline=True,
                        style={"color": styles["title"]["color"], "fontWeight": "bold"},
                        labelStyle={
                            "marginRight": "16px",
                            "fontFamily": styles["title"]["fontFamily"],
                        },
                    ),
                ],
                style={"textAlign": "center", "marginBottom": "20px"},
            ),
            dcc.Store(id="resampled-data"),
            html.Div(
                [
                    html.Div(
                        [
                            dcc.Dropdown(
                                id=f"well-selector-{i}",
                                options=options,
                                placeholder="Select series",
                                style={"marginBottom": "10px", "width": "260px"},
                            ),
                            dcc.Loading(
                                id=f"loading-{i}",
                                type="default",
                                children=[
                                    dcc.Graph(
                                        id=f"plot-{i}",
                                        style={"height": "420px", "width": "100%"},
                                        config={
                                            "displayModeBar": True,
                                            "displaylogo": False,
                                            "scrollZoom": True,
                                            "responsive": True,
                                        },
                                    )
                                ],
                            ),
                        ],
                        style={"marginBottom": "20px", "width": "100%"},
                    )
                    for i in range(4)
                ]
            ),
        ],
        style=styles["container"],
    )
