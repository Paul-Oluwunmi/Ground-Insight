"""Layout for Groundwater Clustering dashboard."""

from dash import dcc, html

from .constants import (
    ALL_SEASONS,
    ALL_WELLS,
    ALL_YEARS,
    DEFAULT_EPS,
    DEFAULT_K,
    DEFAULT_METHOD,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_MODE,
    DEFAULT_RESAMPLE,
    DEFAULT_ROLLING_WINDOW,
    METHOD_OPTIONS,
    MODE_OPTIONS,
    RESAMPLE_OPTIONS,
    SEASON_OPTIONS,
)
from .figures import empty_figure
from .guides import create_cluster_guide
from .styles import COLORS, styles


def create_layout(well_columns, year_opts, date_min=None, date_max=None, has_rainfall=False):
    well_options = [{"label": "All wells", "value": ALL_WELLS}] + [
        {"label": w, "value": w} for w in well_columns
    ]
    cell = {
        **styles["dropdown_container"],
        "marginRight": "0",
        "minWidth": "150px",
        "flex": "1 1 150px",
        "maxWidth": "280px",
    }
    compact = {
        **cell,
        "flex": "0 0 auto",
        "minWidth": "0",
        "maxWidth": "none",
    }

    return html.Div(
        [
            html.H1("Groundwater Clustering", style=styles["title"]),
            create_cluster_guide(),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Cluster by", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-mode",
                                        options=MODE_OPTIONS,
                                        value=DEFAULT_MODE,
                                        clearable=False,
                                        searchable=False,
                                        maxHeight=280,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Wells", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-wells",
                                        options=well_options,
                                        value=[ALL_WELLS],
                                        multi=True,
                                        clearable=False,
                                        searchable=True,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Method", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-method",
                                        options=METHOD_OPTIONS,
                                        value=DEFAULT_METHOD,
                                        clearable=False,
                                        searchable=False,
                                        maxHeight=480,
                                        optionHeight=36,
                                    ),
                                ],
                                style={**cell, "minWidth": "260px", "maxWidth": "360px"},
                            ),
                            html.Div(
                                [
                                    html.Label("Clusters (k) — number or Auto", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="cl-k",
                                        type="text",
                                        value=str(DEFAULT_K),
                                        debounce=True,
                                        style={
                                            "width": "100%",
                                            "padding": "8px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                                style={**compact, "width": "128px"},
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.H4("Filters and series", style=styles["section_heading"]),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Date range", style=styles["dropdown_label"]),
                                    dcc.DatePickerRange(
                                        id="cl-dates",
                                        min_date_allowed=date_min,
                                        max_date_allowed=date_max,
                                        start_date=date_min,
                                        end_date=date_max,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Year", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-year",
                                        options=year_opts,
                                        value=ALL_YEARS,
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("NZ season", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-season",
                                        options=SEASON_OPTIONS,
                                        value=ALL_SEASONS,
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Resample", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-resample",
                                        options=RESAMPLE_OPTIONS,
                                        value=DEFAULT_RESAMPLE,
                                        clearable=False,
                                    ),
                                ],
                                style={**compact, "width": "140px"},
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Use rolling mean", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-rolling",
                                        options=[
                                            {"label": "Yes", "value": "yes"},
                                            {"label": "No — raw levels only", "value": "no"},
                                        ],
                                        value="yes",
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Rolling window (days)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Input(
                                        id="cl-window",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=DEFAULT_ROLLING_WINDOW,
                                        debounce=True,
                                        style={
                                            "width": "100%",
                                            "padding": "8px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Include rainfall", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="cl-rain",
                                        options=[
                                            {
                                                "label": "Yes (daily mode)",
                                                "value": "yes",
                                                "disabled": not has_rainfall,
                                            },
                                            {"label": "No", "value": "no"},
                                        ],
                                        value="no",
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("DBSCAN eps", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="cl-eps",
                                        type="number",
                                        min=0.05,
                                        step=0.05,
                                        value=DEFAULT_EPS,
                                        placeholder="Auto",
                                        debounce=True,
                                        style={
                                            "width": "100%",
                                            "padding": "8px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                                style={**compact, "width": "156px"},
                            ),
                            html.Div(
                                [
                                    html.Label("Min samples", style=styles["dropdown_label"]),
                                    dcc.Input(
                                        id="cl-min-samples",
                                        type="number",
                                        min=2,
                                        step=1,
                                        value=DEFAULT_MIN_SAMPLES,
                                        debounce=True,
                                        style={
                                            "width": "100%",
                                            "padding": "8px",
                                            "boxSizing": "border-box",
                                        },
                                    ),
                                ],
                                style={**compact, "width": "128px"},
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.Div(
                        [
                            html.Button(
                                "Run clustering",
                                id="cl-run",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    html.Div(
                        id="cl-selection",
                        style={
                            "textAlign": "center",
                            "color": styles["dropdown_label"]["color"],
                            "fontFamily": styles["container"]["fontFamily"],
                            "marginTop": "12px",
                            "minHeight": "22px",
                        },
                    ),
                    html.Div(
                        id="cl-status",
                        style={
                            "textAlign": "center",
                            "color": styles["dropdown_label"]["color"],
                            "opacity": 0.85,
                            "fontFamily": styles["container"]["fontFamily"],
                            "marginTop": "6px",
                            "marginBottom": "16px",
                            "minHeight": "28px",
                        },
                    ),
                    html.Div(
                        [
                            html.Label("Groundwater level site", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="cl-plot-well",
                                options=[{"label": w, "value": w} for w in well_columns],
                                value=well_columns[0] if well_columns else None,
                                clearable=False,
                            ),
                        ],
                        style={**cell, "maxWidth": "360px", "marginBottom": "12px"},
                    ),
                    dcc.Store(id="cl-store"),
                    dcc.Download(id="cl-download-excel"),
                    dcc.Download(id="cl-download-csv"),
                    dcc.Loading(
                        children=html.Div(
                            [
                                dcc.Graph(
                                    id="cl-hydro",
                                    figure=empty_figure("Groundwater level plot appears after clustering."),
                                    style={"marginBottom": "28px"},
                                ),
                                dcc.Graph(
                                    id="cl-pca",
                                    figure=empty_figure(),
                                    config={"displayModeBar": True},
                                    style={"marginBottom": "28px"},
                                ),
                                dcc.Graph(
                                    id="cl-cluster-years",
                                    figure=empty_figure("Cluster levels by year appear after clustering."),
                                    style={"marginBottom": "28px"},
                                ),
                                dcc.Graph(
                                    id="cl-years",
                                    figure=empty_figure("Year–month levels appear after clustering."),
                                    style={"marginBottom": "28px"},
                                ),
                                dcc.Graph(
                                    id="cl-cluster-heat",
                                    figure=empty_figure("Cluster year–month maps appear after clustering."),
                                    style={"marginBottom": "28px"},
                                ),
                                html.Div(
                                    dcc.Graph(
                                        id="cl-ks",
                                        figure=empty_figure("Silhouette-by-k appears when Auto k is used."),
                                    ),
                                    id="cl-ks-wrap",
                                    style={"display": "none", "marginBottom": "28px"},
                                ),
                                html.Div(id="cl-tables", style={"marginTop": "16px"}),
                            ]
                        )
                    ),
                    html.Div(
                        [
                            html.H4(
                                "Save results",
                                style={
                                    **styles["section_heading"],
                                    "marginTop": "8px",
                                    "marginBottom": "12px",
                                    "textAlign": "center",
                                    "width": "100%",
                                },
                            ),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Label("Table", style=styles["dropdown_label"]),
                                            dcc.Dropdown(
                                                id="cl-export-table",
                                                options=[{"label": "All tables", "value": "__all__"}],
                                                value="__all__",
                                                clearable=False,
                                            ),
                                        ],
                                        style={**cell, "minWidth": "280px", "flex": "2"},
                                    ),
                                    html.Button(
                                        "Save Excel",
                                        id="cl-save-excel",
                                        n_clicks=0,
                                        style={**styles["button"], "marginTop": "22px"},
                                    ),
                                    html.Button(
                                        "Save CSV",
                                        id="cl-save-csv",
                                        n_clicks=0,
                                        style={
                                            **styles["button"],
                                            "backgroundColor": COLORS["success"],
                                            "marginTop": "22px",
                                        },
                                    ),
                                ],
                                style={
                                    "display": "flex",
                                    "flexWrap": "wrap",
                                    "alignItems": "flex-end",
                                    "justifyContent": "center",
                                    "gap": "12px",
                                    "width": "100%",
                                },
                            ),
                            html.Div(
                                id="cl-export-status",
                                style={
                                    "fontFamily": styles["container"]["fontFamily"],
                                    "fontSize": "13px",
                                    "color": COLORS["text_hint"],
                                    "textAlign": "center",
                                    "marginTop": "10px",
                                },
                            ),
                        ],
                        id="cl-export-bar",
                        style={
                            "display": "none",
                            "flexDirection": "column",
                            "alignItems": "center",
                            "marginTop": "24px",
                            "padding": "16px",
                            "border": f"1px solid {COLORS['border']}",
                            "borderRadius": "8px",
                            "backgroundColor": COLORS["light"],
                        },
                    ),
                ]
            ),
        ],
        style=styles["container"],
    )
