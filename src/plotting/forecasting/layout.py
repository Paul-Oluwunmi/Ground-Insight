"""
Layout for Groundwater Forecasting dashboard.
"""

from dash import dcc, html
from .advanced import create_advanced_settings
from .constants import DEFAULT_RAINFALL_COLUMN
from .guides import create_forecast_guide
from .styles import styles


def create_layout(
    well_columns,
    has_rainfall: bool,
    rain_columns=None,
    default_rain_column=None,
    date_min=None,
    date_max=None,
):
    """
    Create forecasting application layout.

    ``rain_columns`` lists the columns that could hold rainfall;
    ``default_rain_column`` is the one selected at the start (None = none).
    """
    if rain_columns is None:
        rain_columns = [DEFAULT_RAINFALL_COLUMN] if has_rainfall else []
    if default_rain_column is None and has_rainfall and rain_columns:
        default_rain_column = rain_columns[0]
    rain_options = [{"label": c, "value": c} for c in rain_columns]
    well_options = [{"label": w, "value": w} for w in well_columns]
    model_options = [
        {"label": "Persistence", "value": "persistence"},
        {"label": "Seasonal-naive", "value": "seasonal_naive"},
        {"label": "AR(1)", "value": "ar1"},
        {"label": "SARIMAX", "value": "sarimax"},
        {"label": "Random Forest", "value": "random_forest"},
        {"label": "Compare all models", "value": "compare"},
        {"label": "Rolling-origin backtest (AR(1))", "value": "rolling_ar"},
        {"label": "Rolling-origin backtest (Random Forest)", "value": "rolling_rf"},
    ]

    rainfall_banner = html.Div(
        (
            "Rainfall found — pick a column to use it, or None for levels only. "
            "Future rain uses the same dates from past years (averaged)."
            if has_rainfall
            else "No rainfall data. Forecasts use groundwater levels only."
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
                                        value="compare",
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
                                    dcc.Input(
                                        id="forecast-horizon",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=30,
                                        debounce=True,
                                        style={
                                            "width": "100%",
                                            "padding": "8px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Data range (any start and end)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.DatePickerRange(
                                        id="forecast-date-range",
                                        min_date_allowed=date_min,
                                        max_date_allowed=date_max,
                                        start_date=date_min,
                                        end_date=date_max,
                                        initial_visible_month=date_max,
                                        display_format="DD/MM/YYYY",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Rainfall column", style=styles["dropdown_label"]
                                    ),
                                    dcc.Dropdown(
                                        id="forecast-rain-column",
                                        options=rain_options,
                                        value=default_rain_column,
                                        clearable=True,
                                        placeholder="None",
                                        disabled=not rain_options,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    create_advanced_settings(),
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
                            "marginTop": "12px",
                            "marginBottom": "20px",
                            "padding": "4px 8px",
                            "minHeight": "28px",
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
