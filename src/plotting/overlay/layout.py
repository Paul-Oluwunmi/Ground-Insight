"""
Overlay Layout
==============

Dash layout components for the overlay visualization.
"""

from dash import dcc, html

from src.utils.dashboard_styles import styles


def create_layout(well_columns):
    """
    Create the Dash layout for the overlay application.
    """
    return html.Div(
        [
            html.H1("Interactive Well Overlay", style=styles["title"]),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Select Wells:", style=styles["dropdown_label"]),
                            dcc.Dropdown(
                                id="well-selector",
                                options=[{"label": well, "value": well} for well in well_columns],
                                value=[well_columns[0]] if well_columns else [],
                                multi=True,
                            ),
                        ],
                        style=styles["dropdown_container"],
                    ),
                    html.Div(
                        [
                            html.Label("Select Interval:", style=styles["dropdown_label"]),
                            dcc.RadioItems(
                                id="interval-selector",
                                options=[
                                    {"label": "Original ", "value": "original"},
                                    {"label": "Daily ", "value": "D"},
                                    {"label": "Weekly ", "value": "W"},
                                    {"label": "Monthly ", "value": "ME"},
                                    {"label": "6-Monthly ", "value": "6ME"},
                                    {"label": "Yearly ", "value": "Y"},
                                ],
                                value="D",
                                inline=True,
                                style={"color": styles["title"]["color"]},
                                labelStyle={"marginRight": "20px", "fontFamily": styles["title"]["fontFamily"]},
                            ),
                        ],
                        style=styles["dropdown_container"],
                    ),
                ],
                style=styles["selection_group"],
            ),
            dcc.Loading(
                id="loading",
                type="default",
                children=[
                    dcc.Graph(
                        id="overlay-plot",
                        style={"height": "1000px"},
                        config={
                            "displayModeBar": True,
                            "displaylogo": False,
                            "scrollZoom": True,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                        },
                    )
                ],
            ),
        ],
        style=styles["container"],
    )
