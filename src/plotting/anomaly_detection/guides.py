"""Interpretation guide for Anomaly Detection — colour-mapped to the plot."""

from dash import html

from src.utils.dashboard_styles import COLORS, guide_header_cells

from .constants import LINE_COLORS, SIDE_COLORS
from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def _swatch(color: str, label: str = ""):
    """Colour chip (+ optional label)."""
    parts = [
        html.Span(
            "■ ",
            style={
                "color": color,
                "fontSize": "16px",
                "fontWeight": "bold",
            },
        )
    ]
    if label:
        parts.append(html.Span(label, style={"color": COLORS["text"]}))
    return html.Span(parts)


def _key_row(color: str, name: str, meaning: str, alt: bool = False):
    bg = COLORS["light"] if alt else None
    return html.Tr(
        [
            _cell(_swatch(color), bg=bg),
            _cell(name, bg=bg),
            _cell(meaning, bg=bg),
        ]
    )


def create_anomaly_guide():
    key_headers, key_labels = guide_header_cells("Colour", "Name", "Meaning")
    detail_headers, detail_labels = guide_header_cells(
        "What you see", "Colour on the plot", "What it means"
    )
    return html.Div(
        [
            html.H3("Anomaly Detection Guide", style=styles["section_heading"]),
            html.P(
                "Find readings that look unusual — too high, too low, or a sudden jump. "
                "Colours below match the plot and badges.",
                style={"color": COLORS["text_muted"], "marginBottom": "12px"},
            ),
            html.H4(
                "Colour key",
                style={
                    "color": COLORS["text"],
                    "fontSize": "15px",
                    "margin": "0 0 8px 0",
                },
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(label, style=style)
                                for label, style in zip(key_labels, key_headers)
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            _key_row(
                                SIDE_COLORS["UPPER"],
                                "UPPER",
                                "Unusually high (above the top threshold)",
                            ),
                            _key_row(
                                SIDE_COLORS["LOWER"],
                                "LOWER",
                                "Unusually low (below the bottom threshold)",
                                alt=True,
                            ),
                            _key_row(
                                SIDE_COLORS["JUMP"],
                                "JUMP",
                                "Sudden step between consecutive readings",
                            ),
                            _key_row(
                                LINE_COLORS["zscore"],
                                "±2σ lines (red dashed)",
                                "Z-Score upper and lower limits",
                                alt=True,
                            ),
                            _key_row(
                                LINE_COLORS["modified_z"],
                                "Modified Z fences (green dashed)",
                                "MAD-based upper and lower limits",
                            ),
                            _key_row(
                                LINE_COLORS["mean"],
                                "Mean (grey dotted)",
                                "Series average",
                                alt=True,
                            ),
                            _key_row(
                                LINE_COLORS["within"],
                                "Within threshold (light blue)",
                                "Normal points inside the band",
                            ),
                        ]
                    ),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": f"1px solid {COLORS['border']}",
                    "marginBottom": "16px",
                },
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(label, style=style)
                                for label, style in zip(detail_labels, detail_headers)
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    _cell("Z-Score (±2σ)"),
                                    _cell(
                                        [
                                            _swatch(LINE_COLORS["zscore"], "Red ±2σ band"),
                                            html.Br(),
                                            _swatch(SIDE_COLORS["UPPER"], "UPPER markers"),
                                            html.Br(),
                                            _swatch(SIDE_COLORS["LOWER"], "LOWER markers"),
                                        ]
                                    ),
                                    _cell(
                                        "Outside the red band = anomaly. "
                                        "Badge says which side of mean±2σ was crossed. "
                                        "About 5% of ordinary data falls outside ±2σ, so "
                                        "check that flagged points matter. Compared with the "
                                        "whole-series mean, a rising or seasonal series will "
                                        "flag its high and low ends."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Modified Z-Score", bg=COLORS["light"]),
                                    _cell(
                                        [
                                            _swatch(
                                                LINE_COLORS["modified_z"],
                                                "Green MAD fences",
                                            ),
                                            html.Br(),
                                            _swatch(
                                                SIDE_COLORS["UPPER"],
                                                "UPPER / LOWER markers",
                                            ),
                                        ],
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Same upper/lower idea; more robust when levels "
                                        "are skewed.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Rate-of-Change"),
                                    _cell(
                                        _swatch(
                                            SIDE_COLORS["JUMP"],
                                            "Purple JUMP markers",
                                        )
                                    ),
                                    _cell(
                                        "Abrupt step — instrument reset, pumping spike, "
                                        "or splice error. Flags the largest 5% of steps, so "
                                        "some points are flagged on any series. Steps that "
                                        "cross a data gap are skipped."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Pick points", bg=COLORS["light"]),
                                    _cell(
                                        _swatch(
                                            COLORS["primary"],
                                            "Checklist / box-select on the plot",
                                        ),
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Shortlist the anomalies you want to keep or "
                                        "investigate.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Pettitt change-point"),
                                    _cell(
                                        _swatch(
                                            COLORS["warning"],
                                            "Orange regime-shift marker (separate panel)",
                                        )
                                    ),
                                    _cell(
                                        "A lasting level change — not a single point "
                                        "outlier. The p-value assumes independent readings; "
                                        "daily groundwater is not, so read it as \"a shift "
                                        "exists\", not exact significance. Long series are "
                                        "evenly thinned to at most 800 points."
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
                },
            ),
        ],
        style=styles["guide_container"],
    )
