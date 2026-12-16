"""
HTML tables for anomaly detection results — threshold badges + pickable points.
"""

from __future__ import annotations

from typing import List, Optional

from dash import html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY

from .constants import CORE_METHODS, PRIMARY_METHOD, SIDE_COLORS


def _td(**extra):
    style = {
        "padding": "8px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    }
    style.update(extra)
    return style


def _th():
    return _td(backgroundColor=COLORS["light"], fontWeight="bold", textAlign="left")


def _badge(side: str, text: str) -> html.Span:
    color = SIDE_COLORS.get(side, COLORS["danger"])
    return html.Span(
        text,
        style={
            "display": "inline-block",
            "backgroundColor": color,
            "color": "white",
            "padding": "3px 8px",
            "borderRadius": "4px",
            "fontSize": "12px",
            "fontWeight": "600",
            "fontFamily": FONT_FAMILY,
            "lineHeight": "1.3",
        },
    )


def create_summary_table(
    stats: dict,
    masks: dict,
    methods: Optional[List[str]] = None,
) -> html.Div:
    show_methods = methods or list(CORE_METHODS)
    primary = stats.get("primary_method", PRIMARY_METHOD)
    z_thr = stats.get("z_threshold", 2.0)
    rows = [
        ("Points", stats.get("n")),
        ("Primary method", primary),
        (
            "Z-Score upper / lower",
            f"{stats.get('z_upper', float('nan')):.3f} / {stats.get('z_lower', float('nan')):.3f}"
            f"  (±{z_thr:g}σ)",
        ),
        (
            "Modified Z upper / lower",
            f"{stats.get('mz_upper', float('nan')):.3f} / {stats.get('mz_lower', float('nan')):.3f}",
        ),
        (f"Flagged by {primary}", stats.get("n_primary")),
        ("Mean", f"{stats.get('mean', float('nan')):.4f}"),
        ("Std", f"{stats.get('std', float('nan')):.4f}"),
        ("Median", f"{stats.get('median', float('nan')):.4f}"),
    ]
    for name in show_methods:
        mask = masks.get(name)
        if mask is not None:
            rows.append((f"{name} count", int(mask.sum())))

    body = [
        html.Tr(
            [
                html.Td(label, style=_td(fontWeight="bold")),
                html.Td(str(value), style=_td()),
            ]
        )
        for label, value in rows
    ]
    notes = []
    if "Z-Score" in show_methods and not stats.get("std", 0) > 0:
        notes.append("Z-Score unavailable: the series has no spread (all values equal).")
    if "Modified Z-Score" in show_methods and not stats.get("mad", 0) > 0:
        notes.append(
            "Modified Z-Score unavailable: more than half the values are identical "
            "(no spread around the median), so no fences can be drawn."
        )
    note_blocks = [
        html.P(
            text,
            style={"color": COLORS["warning"], "fontWeight": "bold", "fontFamily": FONT_FAMILY},
        )
        for text in notes
    ]
    return html.Div(
        [
            html.H4("Summary", style={"color": COLORS["text"], "fontFamily": FONT_FAMILY}),
            *note_blocks,
            html.Table(
                [html.Tbody(body)],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style={"fontFamily": FONT_FAMILY},
    )


def checklist_options_from_rows(rows: list, value_label: str = "Value") -> list:
    return [
        {
            "label": f"{row.get('Date')} · {row.get('Side')} · {row.get(value_label, row.get('Value'))}",
            "value": row["id"],
        }
        for row in (rows or [])[:200]
        if row.get("id")
    ]


def create_events_table(rows: list, value_label: str = "Value") -> html.Div:
    if not rows:
        return html.Div(
            "No anomalies flagged for the selected methods.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY, "marginTop": "12px"},
        )

    table_body = []
    for i, row in enumerate(rows[:200]):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        side = row.get("Side", "")
        table_body.append(
            html.Tr(
                [
                    html.Td(
                        side,
                        style=_td(
                            fontWeight="bold",
                            color=SIDE_COLORS.get(side, COLORS["text"]),
                        ),
                    ),
                    html.Td(str(row.get("Date", "")), style=_td()),
                    html.Td(str(row.get(value_label, row.get("Value", ""))), style=_td()),
                    html.Td(_badge(side, row.get("Badge", "")), style=_td()),
                    html.Td(str(row.get("Primary score", "")), style=_td()),
                    html.Td(str(row.get("Detected by", "")), style=_td()),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Div(
        [
            html.H4(
                "Flagged anomalies (upper / lower / jump)",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                f"Showing {min(len(rows), 200)} of {len(rows)} points. "
                "Each badge states which threshold was crossed. "
                "Tick points in “Pick anomaly points” below, or box-select on the plot.",
                style={"color": COLORS["text_hint"], "fontSize": "13px", "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Side", style=_th()),
                                html.Th("Date", style=_th()),
                                html.Th(value_label, style=_th()),
                                html.Th("Threshold badge", style=_th()),
                                html.Th("Score", style=_th()),
                                html.Th("Detected by", style=_th()),
                            ]
                        )
                    ),
                    html.Tbody(table_body),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )


def create_picked_summary(rows: list, picked_ids: Optional[List[str]]) -> html.Div:
    picked_ids = picked_ids or []
    if not picked_ids:
        return html.Div(
            "No points picked yet.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )
    by_id = {r["id"]: r for r in rows if "id" in r}
    items = []
    for pid in picked_ids:
        row = by_id.get(pid)
        if not row:
            continue
        items.append(
            html.Li(
                [
                    html.Strong(f"{row.get('Side')} · {row.get('Date')} · "),
                    f"{row.get('Value', row.get('Primary score'))} — ",
                    _badge(row.get("Side", ""), row.get("Badge", "")),
                ],
                style={"marginBottom": "6px"},
            )
        )
    return html.Div(
        [
            html.Strong(
                f"Picked {len(items)} anomal{'y' if len(items) == 1 else 'ies'}:",
                style={"fontFamily": FONT_FAMILY},
            ),
            html.Ul(items),
        ],
        style={"fontFamily": FONT_FAMILY, "color": COLORS["text"]},
    )
