"""
Layout for Groundwater Forecasting dashboard.
"""

from dash import dcc, html
from .guides import create_forecast_guide
from .styles import styles


def create_layout(well_columns, has_rainfall: bool):
    """Create forecasting application layout."""
    well_options = [{"label": w, "value": w} for w in well_columns]
    model_options = [
        {"label": "Persistence baseline", "value": "persistence"},
        {"label": "Seasonal naive (annual)", "value": "seasonal_naive"},
        {"label": "AR(1) + optional rainfall", "value": "ar_ridge"},
        {"label": "SARIMAX-style seasonal ARX", "value": "sarimax"},
        {"label": "Random Forest (recursive)", "value": "random_forest"},
        {"label": "Gradient boosting (recursive)", "value": "gradient_boosting"},
        {"label": "Gradient boosting (direct multistep)", "value": "gradient_boosting_direct"},
        {"label": "Compare all models", "value": "compare"},
        {"label": "Rolling-origin backtest (AR)", "value": "rolling_ar"},
        {"label": "Rolling-origin backtest (RF)", "value": "rolling_rf"},
        {"label": "Rolling-origin backtest (GBM)", "value": "rolling_gbm"},
    ]

    rainfall_banner = html.Div(
        (
            "Rainfall detected: AR / SARIMAX-style / ML models can use rainfall. "
            "Future rain is filled with the recent training mean (not a rain forecast)."
            if has_rainfall
            else "No rainfall detected: forecasting still works using groundwater history only."
        ),
        style=styles["banner_ok"] if has_rainfall else styles["banner_warn"],
    )

    return html.Div(
        [
            html.H1(
                "Groundwater Forecasting",
                style=styles["title"],
            ),
            create_forecast_guide(has_rainfall=has_rainfall),
            html.Div(
                [
                    rainfall_banner,
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Well", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="forecast-well",
                                        options=well_options,
                                        value=well_columns[0] if well_columns else None,
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Model", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="forecast-model",
                                        options=model_options,
                                        value="ar_ridge",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Horizon (days)", style=styles["dropdown_label"]
                                    ),
                                    dcc.Dropdown(
                                        id="forecast-horizon",
                                        options=[
                                            {"label": "7 days", "value": 7},
                                            {"label": "14 days", "value": 14},
                                            {"label": "30 days", "value": 30},
                                            {"label": "60 days", "value": 60},
                                            {"label": "90 days", "value": 90},
                                        ],
                                        value=30,
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Use rainfall (AR model)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="forecast-use-rain",
                                        options=[
                                            {"label": "Yes", "value": "yes"},
                                            {"label": "No", "value": "no"},
                                        ],
                                        value="yes" if has_rainfall else "no",
                                        clearable=False,
                                        disabled=not has_rainfall,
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
                                        id="forecast-show-seasons",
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
                                "Run Forecast",
                                id="forecast-run-button",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    html.Div(
                        id="forecast-status",
                        style={
                            "textAlign": "center",
                            "color": styles["dropdown_label"]["color"],
                            "opacity": 0.7,
                            "fontFamily": styles["container"]["fontFamily"],
                        },
                    ),
                    dcc.Loading(
                        id="forecast-loading",
                        type="default",
                        children=html.Div(
                            [
                                dcc.Graph(id="forecast-plot"),
                                html.Div(id="forecast-metrics", style={"marginTop": "20px"}),
                            ]
                        ),
                    ),
                    html.Div(
                        [
                            html.Button(
                                "Export verification CSV",
                                id="forecast-export-csv-btn",
                                n_clicks=0,
                                style={
                                    **styles["button"],
                                    "marginRight": "10px",
                                    "backgroundColor": "#34495e",
                                },
                            ),
                            html.Button(
                                "Export figures JSON",
                                id="forecast-export-fig-btn",
                                n_clicks=0,
                                style={
                                    **styles["button"],
                                    "backgroundColor": "#34495e",
                                },
                            ),
                        ],
                        style={
                            "display": "flex",
                            "justifyContent": "center",
                            "marginTop": "16px",
                            "gap": "10px",
                        },
                    ),
                    dcc.Download(id="forecast-download-csv"),
                    dcc.Download(id="forecast-download-fig"),
                    dcc.Store(id="forecast-verification-store"),
                ],
                style=styles["card"],
            ),
        ],
        style=styles["container"],
    )
