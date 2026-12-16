"""Layout for Interactive Mann-Kendall dashboard."""

from dash import dcc, html

from .compute import (
    ALL_WELLS,
    DEFAULT_ALPHA,
    DEFAULT_IGNORE_ZEROS,
    DEFAULT_METHOD,
    DEFAULT_RESAMPLE,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_TE_OVERLAP,
    DEFAULT_TE_STEP,
    DEFAULT_TE_WINDOW,
    DEFAULT_USE_ROLLING_MEAN,
    METHOD_OPTIONS,
)
from .figures import empty_figure
from .guides import create_mk_guide
from .styles import COLORS, styles


def create_layout(well_columns):
    """Create the interactive Mann-Kendall application layout."""
    well_options = [{"label": "All wells", "value": ALL_WELLS}] + [
        {"label": w, "value": w} for w in well_columns
    ]
    cell = styles["dropdown_container"]

    return html.Div(
        [
            html.H1("Interactive Mann-Kendall", style=styles["title"]),
            create_mk_guide(),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Method", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="mk-method",
                                        options=METHOD_OPTIONS,
                                        value=DEFAULT_METHOD,
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label("Well", style=styles["dropdown_label"]),
                                    dcc.Dropdown(
                                        id="mk-well",
                                        options=well_options,
                                        value=ALL_WELLS,
                                        clearable=False,
                                        searchable=True,
                                    ),
                                ],
                                style=cell,
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.H4(
                        "Analysis settings",
                        style=styles["section_heading"],
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label(
                                        "Use rolling mean",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="mk-use-rolling",
                                        options=[
                                            {"label": "Yes", "value": "yes"},
                                            {"label": "No — raw levels only", "value": "no"},
                                        ],
                                        value="yes" if DEFAULT_USE_ROLLING_MEAN else "no",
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
                                        id="mk-rolling-window",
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
                                    html.Label(
                                        "Resample frequency",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="mk-resample",
                                        options=[
                                            {"label": "Daily (D)", "value": "D"},
                                            {"label": "Weekly (W)", "value": "W"},
                                            {"label": "Monthly (M)", "value": "M"},
                                        ],
                                        value=DEFAULT_RESAMPLE if DEFAULT_RESAMPLE in {"D", "W", "M"} else "D",
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                            html.Div(
                                [
                                    html.Label(
                                        "Significance level (α)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Input(
                                        id="mk-alpha",
                                        type="number",
                                        min=0.001,
                                        max=0.2,
                                        step=0.01,
                                        value=DEFAULT_ALPHA,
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
                                    html.Label(
                                        "Ignore zero values",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="mk-ignore-zeros",
                                        options=[
                                            {"label": "No", "value": "no"},
                                            {"label": "Yes", "value": "yes"},
                                        ],
                                        value="yes" if DEFAULT_IGNORE_ZEROS else "no",
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.H4(
                        "Time evolution settings",
                        style=styles["section_heading"],
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label(
                                        "Window size (days)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Input(
                                        id="mk-te-window",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=DEFAULT_TE_WINDOW,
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
                                    html.Label(
                                        "Step size (days)",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Input(
                                        id="mk-te-step",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=DEFAULT_TE_STEP,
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
                                    html.Label(
                                        "Overlap windows",
                                        style=styles["dropdown_label"],
                                    ),
                                    dcc.Dropdown(
                                        id="mk-te-overlap",
                                        options=[
                                            {"label": "No", "value": "no"},
                                            {"label": "Yes", "value": "yes"},
                                        ],
                                        value="yes" if DEFAULT_TE_OVERLAP else "no",
                                        clearable=False,
                                    ),
                                ],
                                style=cell,
                            ),
                        ],
                        style=styles["selection_group"],
                    ),
                    html.Div(
                        [
                            html.Button(
                                "Run analysis",
                                id="mk-run-button",
                                n_clicks=0,
                                style=styles["button"],
                            )
                        ],
                        style={"display": "flex", "justifyContent": "center"},
                    ),
                    html.Div(
                        id="mk-status",
                        style={
                            "textAlign": "center",
                            "color": styles["dropdown_label"]["color"],
                            "opacity": 0.85,
                            "fontFamily": styles["container"]["fontFamily"],
                            "marginTop": "12px",
                            "marginBottom": "16px",
                            "minHeight": "28px",
                        },
                    ),
                    dcc.Store(id="mk-results-store"),
                    dcc.Download(id="mk-download-excel"),
                    dcc.Download(id="mk-download-csv"),
                    dcc.Loading(
                        id="mk-loading",
                        type="default",
                        children=html.Div(
                            [
                                dcc.Graph(
                                    id="mk-plot",
                                    figure=empty_figure(),
                                    config={"displayModeBar": True},
                                ),
                                html.Div(id="mk-tables", style={"marginTop": "16px"}),
                            ]
                        ),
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
                                            html.Label(
                                                "Table",
                                                style=styles["dropdown_label"],
                                            ),
                                            dcc.Dropdown(
                                                id="mk-export-table",
                                                options=[
                                                    {
                                                        "label": "All tables",
                                                        "value": "__all__",
                                                    }
                                                ],
                                                value="__all__",
                                                clearable=False,
                                                searchable=True,
                                            ),
                                        ],
                                        style={
                                            **styles["dropdown_container"],
                                            "minWidth": "280px",
                                            "flex": "2",
                                        },
                                    ),
                                    html.Button(
                                        "Save Excel",
                                        id="mk-save-excel",
                                        n_clicks=0,
                                        style={
                                            **styles["button"],
                                            "marginTop": "22px",
                                        },
                                    ),
                                    html.Button(
                                        "Save CSV",
                                        id="mk-save-csv",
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
                                id="mk-export-status",
                                style={
                                    "fontFamily": styles["container"]["fontFamily"],
                                    "fontSize": "13px",
                                    "color": COLORS["text_hint"],
                                    "textAlign": "center",
                                    "marginTop": "10px",
                                    "width": "100%",
                                },
                            ),
                        ],
                        id="mk-export-bar",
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
