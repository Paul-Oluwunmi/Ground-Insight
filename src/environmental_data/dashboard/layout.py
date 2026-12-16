"""
Layout for Environmental Data Processing dashboard.
"""

from dash import dcc, html

from .guides import create_environmental_guide
from .styles import styles


def create_layout(initial_path: str = ""):
    return html.Div(
        [
            html.H1("Environmental Data Processing", style=styles["title"]),
            create_environmental_guide(),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("NetCDF / GRIB file path", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-file-path",
                                        type="text",
                                        value=initial_path or "",
                                        placeholder=r"C:\data\era5_precip.nc",
                                        style={
                                            "width": "100%",
                                            "padding": "10px",
                                            "fontFamily": styles["container"]["fontFamily"],
                                            "fontSize": "14px",
                                        },
                                    ),
                                ],
                                style={"flex": "2", "minWidth": "280px"},
                            ),
                            html.Div(
                                [
                                    html.Label(" ", style=styles["dropdown_label"]),
                                    html.Button(
                                        "Open dataset",
                                        id="env-open-button",
                                        n_clicks=0,
                                        style=styles["button"],
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.Div(id="env-status", style={"textAlign": "center", "marginBottom": "12px"}),
                    html.Div(id="env-inventory"),
                    html.Hr(),
                    html.H3("Extract gridded time series", style=styles["section_heading"]),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Variable", style=styles["dropdown_label"]),
                                    dcc.Dropdown(id="env-variable", options=[], clearable=False),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Extract mode", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="env-mode",
                                        options=[
                                            {"label": "Point", "value": "point"},
                                            {"label": "Bounding-box mean", "value": "bbox"},
                                        ],
                                        value="point",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Latitude (point)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lat",
                                        type="number",
                                        value=-45.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Longitude (point)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lon",
                                        type="number",
                                        value=170.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Lat min (bbox)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lat-min",
                                        type="number",
                                        value=-46.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Lat max (bbox)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lat-max",
                                        type="number",
                                        value=-44.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Lon min (bbox)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lon-min",
                                        type="number",
                                        value=168.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Lon max (bbox)", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-lon-max",
                                        type="number",
                                        value=171.0,
                                        step=0.01,
                                        style={"width": "100%", "padding": "8px"},
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Spatial method (point)", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="env-method",
                                        options=[
                                            {"label": "Nearest grid cell", "value": "nearest"},
                                            {"label": "Linear interpolate", "value": "linear"},
                                            {"label": "IDW (k nearest)", "value": "idw"},
                                        ],
                                        value="nearest",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Resample", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="env-resample",
                                        options=[
                                            {"label": "Native time step", "value": "none"},
                                            {"label": "Daily mean", "value": "D_mean"},
                                            {"label": "Daily sum", "value": "D_sum"},
                                            {"label": "Monthly mean", "value": "MS_mean"},
                                        ],
                                        value="none",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Convert units to", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="env-unit",
                                        options=[
                                            {"label": "Keep source units", "value": "none"},
                                            {"label": "mm", "value": "mm"},
                                            {"label": "m", "value": "m"},
                                            {"label": "°C", "value": "C"},
                                            {"label": "K", "value": "K"},
                                            {"label": "hPa", "value": "hPa"},
                                            {"label": "Pa", "value": "Pa"},
                                        ],
                                        value="none",
                                        clearable=False,
                                    ),
                                ],
                                style=styles["dropdown_container"],
                            ),
                            html.Div(
                                [
                                    html.Label("Output column name", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="env-column",
                                        type="text",
                                        value="",
                                        placeholder="e.g. mm_Rain or T2M",
                                        style={"width": "100%", "padding": "8px"},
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
                                "Extract series",
                                id="env-extract-button",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    dcc.Loading(
                        children=html.Div(
                            [
                                dcc.Graph(id="env-plot"),
                                html.Div(id="env-extract-summary", style={"marginTop": "12px"}),
                                html.Div(id="env-preview-table", style={"marginTop": "12px"}),
                            ]
                        )
                    ),
                    html.Hr(),
                    html.H3("Session handoff", style=styles["section_heading"]),
                    html.Div(id="env-session-status", style={"textAlign": "center", "marginBottom": "10px"}),
                    html.Div(
                        [
                            html.Button(
                                "Publish to session as mm_Rain",
                                id="env-publish-rain-btn",
                                n_clicks=0,
                                style={
                                    **styles["button"],
                                    "marginRight": "10px",
                                    "backgroundColor": "#27ae60",
                                },
                            ),
                            html.Button(
                                "Publish keeping column name",
                                id="env-publish-col-btn",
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
                            "flexWrap": "wrap",
                            "gap": "10px",
                            "marginBottom": "12px",
                        },
                    ),
                    html.Div(id="env-publish-status", style={"textAlign": "center"}),
                    dcc.Store(id="env-dataset-store"),
                    dcc.Store(id="env-extracted-store"),
                ],
                style=styles["card"],
            ),
        ],
        style=styles["container"],
    )
