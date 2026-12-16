"""
UI Components for Statistical Analysis Dashboard
"""

from dash import html
from .styles import styles


def create_statistical_guide():
    """Create the statistical comparison guide table."""
    return html.Div([
        html.H3("Statistical Comparison Guide", 
                style={'marginBottom': '20px', 'color': '#2c3e50'}),
        
        html.Table([
            # Header
            html.Thead(
                html.Tr([
                    html.Th("Measure", style={**styles['table_header'], 'width': '20%'}),
                    html.Th("Description", style={**styles['table_header'], 'width': '40%'}),
                    html.Th("Interpretation", style={**styles['table_header'], 'width': '40%'})
                ])
            ),
            # Body
            html.Tbody([
                # Connection Colours
                html.Tr([
                    html.Td("Connection Colours", style=styles['table_cell']),
                    html.Td([
                        html.Div([
                            html.Span("● ", style={'color': 'green', 'fontSize': '20px'}),
                            "Green: Similar water levels"
                        ]),
                        html.Div([
                            html.Span("● ", style={'color': 'red', 'fontSize': '20px'}),
                            "Red: Different water levels"
                        ])
                    ], style=styles['table_cell']),
                    html.Td([
                        "Green: Wells show similar patterns",
                        html.Br(),
                        "Red: Wells show different patterns"
                    ], style=styles['table_cell'])
                ]),
                # p-value
                html.Tr([
                    html.Td("p-value", style=styles['table_cell']),
                    html.Td("Measures how likely the difference is by chance", style=styles['table_cell']),
                    html.Td([
                        html.Span("p ≤ 0.05:", style={'fontWeight': 'bold'}),
                        " Strong evidence of real difference",
                        html.Br(),
                        html.Span("p > 0.05:", style={'fontWeight': 'bold'}),
                        " Difference could be by chance"
                    ], style=styles['table_cell'])
                ], style={'backgroundColor': '#f8f9fa'}),
                # t-value
                html.Tr([
                    html.Td("t-value", style=styles['table_cell']),
                    html.Td("Shows how large the difference is", style=styles['table_cell']),
                    html.Td([
                        html.Span("|t| > 2:", style={'fontWeight': 'bold'}),
                        " Large difference",
                        html.Br(),
                        html.Span("1 < |t| < 2:", style={'fontWeight': 'bold'}),
                        " Medium difference",
                        html.Br(),
                        html.Span("|t| < 1:", style={'fontWeight': 'bold'}),
                        " Small difference"
                    ], style=styles['table_cell'])
                ]),
                # Effect Size
                html.Tr([
                    html.Td("Effect Size (d)", style=styles['table_cell']),
                    html.Td("Practical importance of the difference", style=styles['table_cell']),
                    html.Td([
                        html.Span("|d| < 0.2:", style={'fontWeight': 'bold'}),
                        " Minor practical difference",
                        html.Br(),
                        html.Span("0.2 ≤ |d| < 0.8:", style={'fontWeight': 'bold'}),
                        " Moderate practical difference",
                        html.Br(),
                        html.Span("|d| ≥ 0.8:", style={'fontWeight': 'bold'}),
                        " Major practical difference"
                    ], style=styles['table_cell'])
                ], style={'backgroundColor': '#f8f9fa'})
            ])
        ], style={
            'width': '100%',
            'borderCollapse': 'collapse',
            'border': '1px solid #dee2e6',
            'marginTop': '10px'
        })
    ], style=styles['guide_container'])


def create_multivariate_guide(has_rainfall: bool = False):
    """Guide for correlation, regression, PCA and feature selection."""
    rain_note = (
        "Rainfall column mm_Rain is available as an optional variable."
        if has_rainfall
        else "No mm_Rain column detected — analysis uses groundwater wells only."
    )
    return html.Div(
        [
            html.H3(
                "Multivariate Analysis Guide",
                style={"marginBottom": "12px", "color": "#2c3e50"},
            ),
            html.P(rain_note, style={"color": "#7f8c8d", "marginBottom": "12px"}),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Measure", style={**styles["table_header"], "width": "22%"}),
                                html.Th("Description", style={**styles["table_header"], "width": "40%"}),
                                html.Th("Interpretation", style={**styles["table_header"], "width": "38%"}),
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td("Pearson / Spearman", style=styles["table_cell"]),
                                    html.Td(
                                        "Pairwise association between aligned daily series.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "r near ±1 = strong linear/monotonic link; * / ** / *** mark p-values.",
                                        style=styles["table_cell"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Td("Partial correlation", style=styles["table_cell"]),
                                    html.Td(
                                        "Association after controlling for all other selected variables.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Useful when wells share a common climate driver.",
                                        style=styles["table_cell"],
                                    ),
                                ],
                                style={"backgroundColor": "#f8f9fa"},
                            ),
                            html.Tr(
                                [
                                    html.Td("Multiple regression", style=styles["table_cell"]),
                                    html.Td(
                                        "OLS of the target well on the other selected variables.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "adj-R² and RMSE summarise fit; check residual plot for structure.",
                                        style=styles["table_cell"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Td("PCA", style=styles["table_cell"]),
                                    html.Td(
                                        "Principal components of standardised selected columns.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Scree shows variance captured; loadings show which wells drive PC1/PC2.",
                                        style=styles["table_cell"],
                                    ),
                                ],
                                style={"backgroundColor": "#f8f9fa"},
                            ),
                            html.Tr(
                                [
                                    html.Td("Feature selection", style=styles["table_cell"]),
                                    html.Td(
                                        "Correlation ranking plus forward selection by adj-R² gain.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Helps choose predictors before forecasting or process interpretation.",
                                        style=styles["table_cell"],
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": "1px solid #dee2e6",
                    "marginTop": "10px",
                },
            ),
        ],
        style=styles["guide_container"],
    )


def create_response_guide(has_rainfall: bool = False):
    """Guide for rainfall–groundwater lag / response analysis."""
    rain_note = (
        "Requires mm_Rain on the working dataset (CSV load or Env Data publish)."
        if has_rainfall
        else "No mm_Rain column detected — load rainfall or publish an Env extract before using this tab."
    )
    return html.Div(
        [
            html.H3(
                "Rainfall–Groundwater Response Guide",
                style={"marginBottom": "12px", "color": "#2c3e50"},
            ),
            html.P(rain_note, style={"color": "#7f8c8d", "marginBottom": "12px"}),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Measure", style={**styles["table_header"], "width": "22%"}),
                                html.Th("Description", style={**styles["table_header"], "width": "40%"}),
                                html.Th("Interpretation", style={**styles["table_header"], "width": "38%"}),
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td("Lag cross-correlation", style=styles["table_cell"]),
                                    html.Td(
                                        "Pearson r between daily rainfall and groundwater at lag 0…N days.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Positive lag = level after rain (usual recharge direction).",
                                        style=styles["table_cell"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Td("Peak lag", style=styles["table_cell"]),
                                    html.Td(
                                        "Lag with the strongest (prefer positive) correlation.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Statistical association only — not a physical recharge proof.",
                                        style=styles["table_cell"],
                                    ),
                                ],
                                style={"backgroundColor": "#f8f9fa"},
                            ),
                            html.Tr(
                                [
                                    html.Td("Cumulative rainfall", style=styles["table_cell"]),
                                    html.Td(
                                        "Correlation of level with trailing 3/7/14/30-day rain totals.",
                                        style=styles["table_cell"],
                                    ),
                                    html.Td(
                                        "Best window hints the accumulation timescale that tracks levels.",
                                        style=styles["table_cell"],
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": "1px solid #dee2e6",
                    "marginTop": "10px",
                },
            ),
        ],
        style=styles["guide_container"],
    )


def create_dropdowns(num_selections, well_options):
    """Create dropdown components for well, year, and month selection."""
    from dash import dcc
    
    dropdown_groups = []
    for i in range(num_selections):
        group = html.Div([
            html.Div([
                html.Div([
                    html.Label(f'Well {i+1}:', style=styles['dropdown_label']),
                    dcc.Dropdown(
                        id={'type': 'well-dropdown', 'index': i},
                        options=well_options,
                        placeholder='Select a well...',
                        style={'width': '100%'}
                    )
                ], style=styles['dropdown_container']),
                
                html.Div([
                    html.Label(f'Year {i+1}:', style=styles['dropdown_label']),
                    dcc.Dropdown(
                        id={'type': 'year-dropdown', 'index': i},
                        options=[],  # Will be populated dynamically
                        placeholder='Select a year...',
                        style={'width': '100%'}
                    )
                ], style=styles['dropdown_container']),
                
                html.Div([
                    html.Label(f'Month {i+1}:', style=styles['dropdown_label']),
                    dcc.Dropdown(
                        id={'type': 'month-dropdown', 'index': i},
                        options=[
                            {'label': month, 'value': month} 
                            for month in ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                        ],
                        placeholder='Select a month...',
                        style={'width': '100%'}
                    )
                ], style=styles['dropdown_container'])
            ], style=styles['selection_group'])
        ], style={'marginBottom': '20px'})
        dropdown_groups.append(group)
    return dropdown_groups

