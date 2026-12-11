"""
Layout for Drought Indices (SPI / SGI / RAI) dashboard.
"""

from dash import dcc, html
from .guides import create_drought_guide
from .styles import styles


def create_layout(well_columns, has_rainfall: bool):
    """Create the drought indices application layout."""
    well_options = [{"label": w, "value": w} for w in well_columns]

    index_options = [
        {"label": "SGI — Standardized Groundwater Index (uses well)", "value": "SGI"},
        {
            "label": "SPI — Standardized Precipitation Index (uses rainfall)"
            + ("" if has_rainfall else " (needs rainfall)"),
            "value": "SPI",
            "disabled": not has_rainfall,
        },
        {
            "label": "RAI — Rainfall Anomaly Index (uses rainfall)"
            + ("" if has_rainfall else " (needs rainfall)"),
            "value": "RAI",
            "disabled": not has_rainfall,
        },
        {
            "label": "MRAI — Modified RAI (uses rainfall)"
            + ("" if has_rainfall else " (needs rainfall)"),
            "value": "MRAI",
            "disabled": not has_rainfall,
        },
    ]

    rainfall_banner = html.Div(
        (
            "Rainfall detected: SPI / RAI / MRAI and SGI are available."
            if has_rainfall
            else "No rainfall detected: SGI (well drought) still works. Load rainfall for SPI/RAI."
        ),
        style=styles["banner_ok"] if has_rainfall else styles["banner_warn"],
    )

    return html.Div(
        [
            html.H1(
                "Drought Indices (SPI / SGI / RAI)",
                style=styles["title"],
            ),
            create_drought_guide(has_rainfall=has_rainfall),
            html.Div(
                [
                    rainfall_banner,
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Index type", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="drought-index-type",
                                        options=index_options,
                                        value="SGI",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Well", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="drought-well",
                                        options=well_options,
                                        value=well_columns[0] if well_columns else None,
                                        clearable=False,
                                        searchable=True,
                                    ),
                                    html.Div(
                                        id="drought-well-hint",
                                        style={
                                            "fontSize": "12px",
                                            "color": "#7f8c8d",
                                            "marginTop": "6px",
                                            "fontFamily": styles["container"]["fontFamily"],
                                        },
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Timescale (months)", style=styles["dropdown_label"]
                                    ),
                                    dcc.Dropdown(
                                        id="drought-timescale",
                                        options=[
                                            {"label": "1 month", "value": 1},
                                            {"label": "3 months", "value": 3},
                                            {"label": "6 months", "value": 6},
                                            {"label": "12 months", "value": 12},
                                        ],
                                        value=3,
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "SPI distribution", style=styles["dropdown_label"]
                                    ),
                                    dcc.Dropdown(
                                        id="drought-spi-dist",
                                        options=[
                                            {"label": "Gamma (recommended)", "value": "gamma"},
                                            {"label": "Pearson III", "value": "pearson3"},
                                            {"label": "Fisk (log-logistic)", "value": "fisk"},
                                            {"label": "Lognormal", "value": "lognorm"},
                                        ],
                                        value="gamma",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Reference period (SPI/SGI fit)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="drought-ref-mode",
                                        options=[
                                            {
                                                "label": "Full record",
                                                "value": "full",
                                            },
                                            {
                                                "label": "First 30 calendar years",
                                                "value": "first_30",
                                            },
                                            {
                                                "label": "Last 30 calendar years",
                                                "value": "last_30",
                                            },
                                        ],
                                        value="full",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Show NZ seasons", style=styles["dropdown_label"]
                                    ),
                                    dcc.Dropdown(
                                        id="drought-show-seasons",
                                        options=[
                                            {"label": "Yes", "value": "yes"},
                                            {"label": "No", "value": "no"},
                                        ],
                                        value="yes",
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
                                "Compute Drought Index",
                                id="drought-compute-button",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    html.Div(
                        id="drought-status",
                        style={
                            "textAlign": "center",
                            "color": styles["dropdown_label"]["color"],
                            "opacity": 0.7,
                            "fontFamily": styles["container"]["fontFamily"],
                        },
                    ),
                    dcc.Loading(
                        id="drought-loading",
                        type="default",
                        children=html.Div(
                            [
                                dcc.Graph(id="drought-plot"),
                                dcc.Graph(id="drought-heatmap"),
                                html.Div(id="drought-summary", style={"marginTop": "20px"}),
                                html.Div(id="drought-events", style={"marginTop": "10px"}),
                            ]
                        ),
                    ),
                ],
                style=styles["card"],
            ),
        ],
        style=styles["container"],
    )
