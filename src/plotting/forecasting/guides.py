"""
Interpretation guide for Groundwater Forecasting — same layout as Statistical Analysis.
"""

from dash import html

from src.utils.dashboard_styles import COLORS, guide_header_cells

from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def create_forecast_guide(has_rainfall: bool):
    """Guide table: Measure | Description | Interpretation."""
    rain_note = (
        html.Span(
            [
                html.Span("● ", style={"color": COLORS["success"], "fontSize": "18px"}),
                "Rainfall loaded — AR model can use rainfall as an extra clue.",
            ]
        )
        if has_rainfall
        else html.Span(
            [
                html.Span("● ", style={"color": COLORS["warning"], "fontSize": "18px"}),
                "No rainfall loaded — all models still run using groundwater history only.",
            ]
        )
    )

    header_styles, header_labels = guide_header_cells(
        "Measure", "Description", "Interpretation"
    )

    return html.Div(
        [
            html.H3("Groundwater Forecasting Guide", style=styles["section_heading"]),
            html.P(rain_note, style={"marginBottom": "15px", "color": COLORS["text_muted"]}),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(label, style=style)
                                for label, style in zip(header_labels, header_styles)
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    _cell("Hold-out test"),
                                    _cell(
                                        "Hide the last N days, forecast them, then compare "
                                        "with what really happened."
                                    ),
                                    _cell(
                                        "Honest skill testing — the model cannot peek at the future."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell(
                                        [
                                            html.Span(
                                                "● ", style={"color": COLORS["success"]}
                                            ),
                                            "Hold-out observed",
                                        ],
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Real groundwater levels in the test window.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Green line/markers on the plot.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell(
                                        [
                                            html.Span(
                                                "● ", style={"color": COLORS["warning"]}
                                            ),
                                            "Hold-out forecast",
                                        ]
                                    ),
                                    _cell(
                                        "What the model predicted for that same test window."
                                    ),
                                    _cell(
                                        "Orange dashed line — closer to green = better skill."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell(
                                        [
                                            html.Span(
                                                "● ", style={"color": COLORS["primary"]}
                                            ),
                                            "Forward forecast",
                                        ],
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Prediction beyond the last observation (planning horizon).",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Blue line after the forecast-origin marker.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Prediction interval"),
                                    _cell(
                                        "Lead-time residual quantiles (10th–90th) from "
                                        "rolling-origin folds. Day-1 uncertainty can differ from "
                                        "day-30. Future rain is filled with the mean of the last "
                                        "30 training days (not a rain forecast)."
                                    ),
                                    _cell(
                                        "Check the coverage table: empirical coverage on the "
                                        "latest hold-out should be near the nominal 80%. Large "
                                        "gaps mean the band is miscalibrated for this well/horizon."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Rolling-origin", bg=COLORS["light"]),
                                    _cell(
                                        "Repeats the hold-out test at several earlier origins.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Mean RMSE/NSE across folds is more trustworthy than a "
                                        "single split.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("MAE / RMSE"),
                                    _cell(
                                        "Average size of forecast errors. RMSE penalises large "
                                        "mistakes more strongly."
                                    ),
                                    _cell(
                                        [
                                            html.Span(
                                                "Lower is better. ",
                                                style={"fontWeight": "bold"},
                                            ),
                                            "Compare models on the same well and horizon.",
                                        ]
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Bias", bg=COLORS["light"]),
                                    _cell(
                                        "Average (prediction − observation). Positive means the "
                                        "model sits too high.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Near zero is ideal. Large bias means systematic "
                                        "over/under-prediction.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("NSE"),
                                    _cell(
                                        "Nash–Sutcliffe Efficiency — skill versus predicting "
                                        "the mean of the observations."
                                    ),
                                    _cell(
                                        [
                                            html.Div("1.0 = perfect"),
                                            html.Div("0.0 = only as good as the mean"),
                                            html.Div("< 0 = worse than the mean"),
                                        ]
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("KGE", bg=COLORS["light"]),
                                    _cell(
                                        "Kling–Gupta Efficiency — balances correlation, "
                                        "variability and bias.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "1.0 is ideal. Useful hydrological skill score alongside NSE.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("NZ seasons"),
                                    _cell(
                                        [
                                            html.Span(
                                                "Summer ",
                                                style={"color": "#FF6B35", "fontWeight": "bold"},
                                            ),
                                            html.Span(
                                                "Autumn ",
                                                style={"color": "#8B4513", "fontWeight": "bold"},
                                            ),
                                            html.Span(
                                                "Winter ",
                                                style={"color": "#4682B4", "fontWeight": "bold"},
                                            ),
                                            html.Span(
                                                "Spring",
                                                style={"color": "#32CD32", "fontWeight": "bold"},
                                            ),
                                        ]
                                    ),
                                    _cell(
                                        "Background season strips show whether forecast windows "
                                        "sit in wet or dry parts of the year."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Compare all models", bg=COLORS["light"]),
                                    _cell(
                                        "Runs persistence, seasonal-naive, AR(1), SARIMAX-style, "
                                        "Random Forest and gradient boosting on the same hold-out.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Use the comparison table to see which method wins before "
                                        "trusting a forward forecast.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("SARIMAX-style"),
                                    _cell(
                                        "Seasonal ARX: level_t = c + φ y_{t-1} + Φ y_{t-7} + β rain_{t-1}. "
                                        "LAPACK-free moment fit (statsmodels SARIMAX avoided for robustness)."
                                    ),
                                    _cell(
                                        "Use when weekly seasonality and rainfall matter. Same rain-fill rule as AR(1)."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Gradient boosting", bg=COLORS["light"]),
                                    _cell(
                                        "Recursive: iterate a one-day GBM. Direct multistep: one model per lead "
                                        "using only issue-time features (no recursive feedback).",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Direct multistep is preferred for longer horizons when checking lead-time skill.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("CRPS"),
                                    _cell(
                                        "Continuous Ranked Probability Score for the residual "
                                        "ensemble (point forecast + earlier rolling-origin residuals). "
                                        "A Gaussian CRPS fallback is shown when the ensemble is thin."
                                    ),
                                    _cell(
                                        [
                                            html.Span(
                                                "Lower is better. ",
                                                style={"fontWeight": "bold"},
                                            ),
                                            "Uses only prior folds — no future leakage.",
                                        ]
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Brier score", bg=COLORS["light"]),
                                    _cell(
                                        "Scores forecast probabilities that groundwater falls below "
                                        "the training 20th-percentile (low-level / drought event).",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "0 = perfect; 1 = worst. Compare models on the same threshold.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Reliability diagram"),
                                    _cell(
                                        "Bins predicted event probabilities and plots them against "
                                        "observed frequencies (with sample counts per bin)."
                                    ),
                                    _cell(
                                        "Points on the diagonal are well calibrated; large departures "
                                        "mean over- or under-confident event probabilities."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Lead-time skill", bg=COLORS["light"]),
                                    _cell(
                                        "Per-lead RMSE versus persistence and seasonal-naive across "
                                        "rolling-origin folds.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Skill = 1 − RMSE_model / RMSE_baseline. Positive values beat "
                                        "the baseline at that horizon day.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": f"1px solid {COLORS['border']}",
                    "marginTop": "10px",
                },
            ),
            html.P(
                "Tip: always beat the persistence baseline before claiming a model is useful. "
                "Then check rolling-origin means before trusting a forward forecast.",
                style={
                    "color": COLORS["text_hint"],
                    "fontSize": "13px",
                    "marginTop": "12px",
                },
            ),
        ],
        style=styles["guide_container"],
    )
