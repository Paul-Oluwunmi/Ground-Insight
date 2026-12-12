"""
HTML summary and event tables for drought indices.
"""

from __future__ import annotations

from dash import html

from src.utils.dashboard_styles import COLORS

from .constants import (
    EVENT_MIN_DURATION_MONTHS,
    EVENT_THRESHOLD,
    EVENTS_TABLE_MAX_ROWS,
)


def create_summary_table(summary: dict) -> html.Div:
    """Render a compact HTML summary table with colour cues."""
    if not summary or summary.get("n", 0) == 0:
        return html.Div("No summary available.", style={"color": COLORS["text_hint"]})

    drought_pct = summary.get("pct_moderate_drought", float("nan"))
    if drought_pct >= 30:
        drought_color = COLORS["danger"]
    elif drought_pct >= 15:
        drought_color = COLORS["warning"]
    else:
        drought_color = COLORS["success"]

    rows = [
        ("Index", summary.get("index_type")),
        ("Source", summary.get("source")),
        ("Timescale (months)", summary.get("timescale_months")),
        ("SPI distribution", summary.get("distribution", "—")),
        ("Reference period", summary.get("reference_label", "—")),
        ("Record length (years)", summary.get("record_length_years", "—")),
        ("Months", summary.get("n")),
        ("Months missing / excluded", summary.get("n_months_missing", "—")),
        ("Mean", f"{summary.get('mean', float('nan')):.2f}"),
        ("Min", f"{summary.get('min', float('nan')):.2f}"),
        ("Max", f"{summary.get('max', float('nan')):.2f}"),
        ("% ≤ −1.0 (moderate+)", f"{summary.get('pct_moderate_drought', float('nan')):.1f}%"),
        ("% ≤ −1.5 (severe+)", f"{summary.get('pct_severe_drought', float('nan')):.1f}%"),
        ("% ≤ −2.0 (extreme)", f"{summary.get('pct_extreme_drought', float('nan')):.1f}%"),
        (
            f"Drought events (≤ {EVENT_THRESHOLD}, ≥ {EVENT_MIN_DURATION_MONTHS} month)",
            summary.get("n_events_le_minus1", 0),
        ),
    ]

    warning = None
    if summary.get("short_record_warning"):
        warning = html.P(
            (
                f"Record length is {summary.get('record_length_years', '?')} years "
                "(under the recommended 30 years for stable SPI/SGI climatology). "
                "Treat severity classes cautiously."
            ),
            style={
                "color": COLORS["warning"],
                "fontWeight": "bold",
                "fontFamily": "Arial, sans-serif",
            },
        )

    ref_warning = None
    if summary.get("reference_warning"):
        ref_warning = html.P(
            summary["reference_warning"],
            style={
                "color": COLORS["warning"],
                "fontWeight": "bold",
                "fontFamily": "Arial, sans-serif",
            },
        )

    return html.Div(
        [
            html.H4(
                "Summary",
                style={
                    "color": COLORS["text"],
                    "marginBottom": "10px",
                    "fontFamily": "Arial, sans-serif",
                },
            ),
            warning if warning else html.Div(),
            ref_warning if ref_warning else html.Div(),
            html.P(
                [
                    "Drought frequency cue: ",
                    html.Span(
                        f"{drought_pct:.1f}% of values ≤ −1.0",
                        style={"color": drought_color, "fontWeight": "bold"},
                    ),
                ],
                style={"color": COLORS["text_muted"], "fontFamily": "Arial, sans-serif"},
            ),
            html.Table(
                [
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(
                                        label,
                                        style={
                                            "border": f"1px solid {COLORS['border']}",
                                            "padding": "10px",
                                            "fontWeight": "bold",
                                            "color": COLORS["text"],
                                            "width": "40%",
                                            "fontFamily": "Arial, sans-serif",
                                        },
                                    ),
                                    html.Td(
                                        str(value),
                                        style={
                                            "border": f"1px solid {COLORS['border']}",
                                            "padding": "10px",
                                            "color": COLORS["text"],
                                            "fontFamily": "Arial, sans-serif",
                                        },
                                    ),
                                ]
                            )
                            for label, value in rows
                        ]
                    )
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "10px"},
            ),
        ]
    )


def create_events_table(events: list) -> html.Div:
    """Render drought-event runs as an HTML table."""
    if not events:
        return html.Div(
            (
                f"No drought events found at threshold ≤ {EVENT_THRESHOLD} "
                f"lasting ≥ {EVENT_MIN_DURATION_MONTHS} month."
            ),
            style={
                "color": COLORS["text_hint"],
                "marginTop": "12px",
                "fontFamily": "Arial, sans-serif",
            },
        )

    header = [
        "Start",
        "End",
        "Duration (months)",
        "Min",
        "Intensity",
        "Severity",
        "Class",
        "Recovery (months)",
    ]
    cell = {
        "padding": "8px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": "Arial, sans-serif",
        "color": COLORS["text"],
    }
    rows = []
    for ev in events[:EVENTS_TABLE_MAX_ROWS]:
        rec = ev.get("recovery_months")
        rows.append(
            html.Tr(
                [
                    html.Td(ev["start"].strftime("%Y-%m-%d"), style=cell),
                    html.Td(ev["end"].strftime("%Y-%m-%d"), style=cell),
                    html.Td(str(ev["duration_months"]), style=cell),
                    html.Td(f"{ev['min_index']:.2f}", style=cell),
                    html.Td(f"{ev.get('intensity', float('nan')):.2f}", style=cell),
                    html.Td(f"{ev.get('severity', float('nan')):.1f}", style=cell),
                    html.Td(str(ev.get("severity_class", "")), style=cell),
                    html.Td("—" if rec is None else str(rec), style=cell),
                ]
            )
        )

    shown = min(len(events), EVENTS_TABLE_MAX_ROWS)
    return html.Div(
        [
            html.H4(
                f"Drought events (≤ {EVENT_THRESHOLD}, ≥ {EVENT_MIN_DURATION_MONTHS} month)",
                style={"color": COLORS["text"], "fontFamily": "Arial, sans-serif"},
            ),
            html.P(
                f"Showing {shown} of {len(events)} events.",
                style={
                    "color": COLORS["text_hint"],
                    "fontSize": "13px",
                    "fontFamily": "Arial, sans-serif",
                },
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(
                                    h,
                                    style={
                                        "padding": "8px",
                                        "border": f"1px solid {COLORS['border']}",
                                        "backgroundColor": COLORS["light"],
                                        "textAlign": "left",
                                        "fontFamily": "Arial, sans-serif",
                                        "color": COLORS["text"],
                                    },
                                )
                                for h in header
                            ]
                        )
                    ),
                    html.Tbody(rows),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": "Arial, sans-serif"},
    )
