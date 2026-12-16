"""
Interpretation guide for Drought Indices — same layout as Statistical Analysis.
"""

from dash import html

from src.utils.dashboard_styles import COLORS, guide_header_cells

from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def create_drought_guide(has_rainfall: bool):
    """Guide table: Measure | Description | Interpretation."""
    rain_note = (
        html.Span(
            [
                html.Span("● ", style={"color": COLORS["success"], "fontSize": "18px"}),
                "Rainfall is loaded — SPI / RAI / MRAI and SGI are available.",
            ]
        )
        if has_rainfall
        else html.Span(
            [
                html.Span("● ", style={"color": COLORS["warning"], "fontSize": "18px"}),
                "No rainfall loaded — use SGI on well data. SPI / RAI need mm_Rain.",
            ]
        )
    )

    header_styles, header_labels = guide_header_cells(
        "Measure", "Description", "Interpretation"
    )

    return html.Div(
        [
            html.H3("Drought Index Guide", style=styles["section_heading"]),
            html.P(
                "Choose the index that matches your question and available data "
                "(rainfall vs well levels).",
                style={
                    "color": COLORS["text_muted"],
                    "marginBottom": "12px",
                    "fontWeight": "bold",
                },
            ),
            html.P(rain_note, style={"marginBottom": "16px", "color": COLORS["text_muted"]}),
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
                                    _cell("SPI"),
                                    _cell(
                                        "Standardised Precipitation Index from rainfall "
                                        "(mm_Rain). Well dropdown is not used."
                                    ),
                                    _cell(
                                        "Answers whether recent rainfall has been unusually "
                                        "dry or wet versus the historical climate. Negative = drier."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("SGI", bg=COLORS["light"]),
                                    _cell(
                                        "Standardised Groundwater Index from the selected well’s "
                                        "groundwater levels.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Answers whether groundwater is unusually low or high "
                                        "versus the same time of year historically. Negative = lower.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("RAI / MRAI"),
                                    _cell(
                                        "Rainfall Anomaly Index and Modified RAI — simpler "
                                        "rainfall drought scores (rainfall only)."
                                    ),
                                    _cell(
                                        "Quick rainfall check alongside SPI. Same input "
                                        "requirement: mm_Rain must be loaded."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Colour bands", bg=COLORS["light"]),
                                    _cell(
                                        [
                                            html.Div(
                                                [
                                                    html.Span("■ ", style={"color": "#990000"}),
                                                    "Extreme drought (≤ −2.0)",
                                                ]
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("■ ", style={"color": "#e60000"}),
                                                    "Severe drought (−2.0 to −1.5)",
                                                ]
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("■ ", style={"color": "#ff8000"}),
                                                    "Moderate drought (−1.5 to −1.0)",
                                                ]
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("■ ", style={"color": "#2ecc71"}),
                                                    "Near normal (−1.0 to 1.0)",
                                                ]
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("■ ", style={"color": "#2980b9"}),
                                                    "Wet conditions (> 1.0)",
                                                ]
                                            ),
                                        ],
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Background colours on the plot match these bands so "
                                        "drought severity is visible at a glance.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Timescale"),
                                    _cell(
                                        "Data are first turned into one value per calendar month "
                                        "(rainfall = monthly total, well = monthly mean). The "
                                        "timescale (1 / 3 / 6 / 12) is how many consecutive months "
                                        "are combined: rainfall is summed, groundwater is averaged. "
                                        "It does not resample the data."
                                    ),
                                    _cell(
                                        "The plot has one point per month (stamped at month end). "
                                        "A 3-month index shows that month plus the two before it. "
                                        "Months with too little data are left out, never counted "
                                        "as zero rainfall. Short timescales react quickly; long "
                                        "timescales show lingering drought."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Reference period", bg=COLORS["light"]),
                                    _cell(
                                        "Years used to fit SPI/SGI distributions (full record, "
                                        "first 30 years, or last 30 years).",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Out-of-reference years are scored with reference-period "
                                        "parameters. Prefer ≥ 30 years of record when possible.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("NZ seasons", bg=COLORS["light"]),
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
                                        ],
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Season strips show whether dry/wet spells align with "
                                        "summer, autumn, winter or spring.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Heatmap + events"),
                                    _cell(
                                        "Monthly year×month heatmap and drought runs "
                                        "(runs of months with index ≤ −1), with intensity, "
                                        "severity, class and recovery months."
                                    ),
                                    _cell(
                                        "Intensity = |min index|; severity = cumulative deficit "
                                        "below −1; recovery = months until index returns to ≥ 0. "
                                        "Missing months break events instead of joining them."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("SPEI", bg=COLORS["light"]),
                                    _cell(
                                        "Needs rainfall minus evaporation (PET). Ground-Insight "
                                        "does not currently load PET data.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Not enabled. Use SPI/RAI (rain) and SGI (wells) instead.",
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
                "Tip: for groundwater drought at a site, choose SGI and pick the well. "
                "For meteorological drought from the loaded rain series, choose SPI.",
                style={
                    "color": COLORS["text_hint"],
                    "fontSize": "13px",
                    "marginTop": "12px",
                },
            ),
        ],
        style=styles["guide_container"],
    )
