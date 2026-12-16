"""
Layout creation for Statistical Analysis Dashboard
"""

from dash import html, dcc
from .styles import TAB_SELECTED_STYLE, TAB_STYLE, styles
from .components import (
    create_statistical_guide,
    create_dropdowns,
    create_multivariate_guide,
    create_response_guide,
)


def create_layout(well_columns=None, has_rainfall: bool = False):
    """Create the application layout with comparison, multivariate, and response tabs."""
    well_columns = well_columns or []
    well_options = [{"label": w, "value": w} for w in well_columns]
    default_wells = well_columns[: min(4, len(well_columns))]
    if has_rainfall:
        feature_options = well_options + [{"label": "mm_Rain (rainfall)", "value": "mm_Rain"}]
    else:
        feature_options = well_options
    tab_style = TAB_STYLE
    tab_selected = TAB_SELECTED_STYLE

    comparison_panel = html.Div(
        [
            create_statistical_guide(),
            html.Div(
                [
                    html.Label(
                        "Number of Wells to Compare:",
                        style={
                            **styles["dropdown_label"],
                            "fontSize": "18px",
                            "marginBottom": "15px",
                            "display": "block",
                            "textAlign": "center",
                        },
                    ),
                    dcc.Slider(
                        id="num-selections-slider",
                        min=1,
                        max=12,
                        value=1,
                        marks={
                            i: {
                                "label": str(i),
                                "style": {
                                    "fontSize": "16px",
                                    "fontWeight": "bold",
                                    "color": styles["title"]["color"],
                                },
                            }
                            for i in range(1, 13)
                        },
                        step=1,
                        included=True,
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ],
                style={
                    "width": "80%",
                    "margin": "30px auto",
                    "padding": "20px",
                    "backgroundColor": "#ffffff",
                    "borderRadius": "10px",
                    "boxShadow": "0 2px 4px rgba(0,0,0,0.05)",
                },
            ),
            html.Div(id="dropdown-container", style={"margin": "20px"}),
            html.Div(
                [
                    html.Button(
                        "Generate Statistical Comparison",
                        id="update-button",
                        style=styles["button"],
                    )
                ],
                style={
                    "display": "flex",
                    "justifyContent": "center",
                    "marginTop": "20px",
                    "marginBottom": "20px",
                },
            ),
            html.Div(id="plot-container"),
        ]
    )

    multivariate_panel = html.Div(
        [
            create_multivariate_guide(has_rainfall=has_rainfall),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Variables (wells ± rainfall)", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="mv-features",
                                options=feature_options,
                                value=default_wells,
                                multi=True,
                                placeholder="Select ≥ 2 columns",
                            ),
                        ],
                        style={"flex": "2", "minWidth": "240px", "margin": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Target (regression / selection)", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="mv-target",
                                options=well_options,
                                value=well_columns[0] if well_columns else None,
                                clearable=False,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "180px", "margin": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Correlation method", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="mv-corr-method",
                                options=[
                                    {"label": "Pearson", "value": "pearson"},
                                    {"label": "Spearman", "value": "spearman"},
                                    {"label": "Partial (precision matrix)", "value": "partial"},
                                ],
                                value="pearson",
                                clearable=False,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "200px", "margin": "8px"},
                    ),
                ],
                style={"display": "flex", "flexWrap": "wrap", "alignItems": "flex-end"},
            ),
            html.Div(
                [
                    html.Button(
                        "Run Multivariate Analysis",
                        id="mv-run-button",
                        n_clicks=0,
                        style=styles["button"],
                    )
                ],
                style={"display": "flex", "justifyContent": "center", "margin": "16px 0"},
            ),
            html.Div(id="mv-status", style={"textAlign": "center", "color": "#7f8c8d"}),
            dcc.Loading(
                id="mv-loading",
                type="default",
                children=html.Div(id="mv-results"),
            ),
        ],
        style={"backgroundColor": "#ffffff", "padding": "10px"},
    )

    response_panel = html.Div(
        [
            create_response_guide(has_rainfall=has_rainfall),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Groundwater well", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="rgw-well",
                                options=well_options,
                                value=well_columns[0] if well_columns else None,
                                clearable=False,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "200px", "margin": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Max lag (days)", style=styles["dropdown_label"]),
                            dcc.Slider(
                                id="rgw-max-lag",
                                min=7,
                                max=120,
                                step=1,
                                value=60,
                                marks={7: "7", 30: "30", 60: "60", 90: "90", 120: "120"},
                                tooltip={"placement": "bottom", "always_visible": True},
                            ),
                        ],
                        style={"flex": "2", "minWidth": "260px", "margin": "8px"},
                    ),
                ],
                style={"display": "flex", "flexWrap": "wrap", "alignItems": "flex-end"},
            ),
            html.Div(
                [
                    html.Button(
                        "Run Rainfall–GW Response",
                        id="rgw-run-button",
                        n_clicks=0,
                        style=styles["button"],
                        disabled=not has_rainfall,
                    )
                ],
                style={"display": "flex", "justifyContent": "center", "margin": "16px 0"},
            ),
            html.Div(id="rgw-status", style={"textAlign": "center", "color": "#7f8c8d"}),
            dcc.Loading(
                id="rgw-loading",
                type="default",
                children=html.Div(id="rgw-results"),
            ),
        ],
        style={"backgroundColor": "#ffffff", "padding": "10px"},
    )

    return html.Div(
        [
            html.H1("Groundwater Statistical Analysis", style=styles["title"]),
            dcc.Tabs(
                id="stats-tabs",
                value="comparison",
                children=[
                    dcc.Tab(
                        label="Well comparison",
                        value="comparison",
                        children=comparison_panel,
                        style=tab_style,
                        selected_style=tab_selected,
                    ),
                    dcc.Tab(
                        label="Multivariate analysis",
                        value="multivariate",
                        children=multivariate_panel,
                        style=tab_style,
                        selected_style=tab_selected,
                    ),
                    dcc.Tab(
                        label="Rainfall–GW response",
                        value="response",
                        children=response_panel,
                        style=tab_style,
                        selected_style=tab_selected,
                    ),
                ],
            ),
        ],
        style=styles["container"],
    )
