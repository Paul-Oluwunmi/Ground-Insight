"""HTML table for static hydrograph statistics."""

from __future__ import annotations

from typing import List, Tuple

from dash import html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY


def create_stats_table(rows: List[Tuple[str, str]]) -> html.Div:
    if not rows:
        return html.Div(
            "No statistics available for this selection.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )

    body = []
    for i, (label, value) in enumerate(rows):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(
                        label,
                        style={
                            "padding": "8px 12px",
                            "border": f"1px solid {COLORS['border']}",
                            "fontFamily": FONT_FAMILY,
                            "fontWeight": "bold",
                            "color": COLORS["text"],
                            "width": "45%",
                        },
                    ),
                    html.Td(
                        value,
                        style={
                            "padding": "8px 12px",
                            "border": f"1px solid {COLORS['border']}",
                            "fontFamily": FONT_FAMILY,
                            "color": COLORS["text"],
                        },
                    ),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Table(
        [
            html.Thead(
                html.Tr(
                    [
                        html.Th(
                            "Statistic",
                            style={
                                "padding": "10px 12px",
                                "border": f"1px solid {COLORS['border']}",
                                "backgroundColor": COLORS["light"],
                                "fontFamily": FONT_FAMILY,
                                "textAlign": "left",
                            },
                        ),
                        html.Th(
                            "Value",
                            style={
                                "padding": "10px 12px",
                                "border": f"1px solid {COLORS['border']}",
                                "backgroundColor": COLORS["light"],
                                "fontFamily": FONT_FAMILY,
                                "textAlign": "left",
                            },
                        ),
                    ]
                )
            ),
            html.Tbody(body),
        ],
        style={"width": "100%", "borderCollapse": "collapse", "fontFamily": FONT_FAMILY},
    )
