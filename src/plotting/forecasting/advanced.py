"""
"Advanced settings" panel for the forecasting dashboard.

Every field maps to one entry in ``ForecastSettings`` (see ``settings.py``) and
is pre-filled with that setting's default. Leaving a box empty uses the default.
The same ``FIELDS`` table drives the layout and the callbacks, so a new setting
only needs adding here and in ``settings.py``.
"""

from __future__ import annotations

from dash import dcc, html

from src.utils.dashboard_styles import COLORS

from .settings import DEFAULT_SETTINGS as D
from .styles import styles


def _list_text(values) -> str:
    return ", ".join(str(v) for v in values)


# (group, key, label, kind, default, help)
# kind: "number" (any number) or "text" (comma-separated whole numbers).
FIELDS = [
    (
        "Prediction band and scoring",
        "interval_coverage_pct",
        "Prediction band covers (%)",
        "number",
        round(D.interval_coverage * 100, 6),
        "How much of the real values the shaded band should hold. A higher "
        "percentage gives a wider band.",
    ),
    (
        "Prediction band and scoring",
        "n_origins",
        "Number of earlier tests",
        "number",
        D.n_origins,
        "How many earlier starting points are used to measure past errors "
        "(they build the band and the lead-time scores). More is steadier but slower.",
    ),
    (
        "Prediction band and scoring",
        "origin_step",
        "Days between earlier tests",
        "number",
        None,
        "Leave empty for automatic (about half the horizon, never fewer than "
        "a week).",
    ),
    (
        "Prediction band and scoring",
        "event_quantile_pct",
        "Low-water event (%)",
        "number",
        round(D.event_quantile * 100, 6),
        "The Brier score asks for the chance of the lowest this-many percent of "
        "your training readings.",
    ),
    (
        "Model settings",
        "seasonal_period",
        "SARIMAX repeat length (days)",
        "number",
        D.seasonal_period,
        "Length of the repeating pattern the SARIMAX model looks back over "
        "(7 = weekly).",
    ),
    (
        "Data check (level shifts)",
        "shift_alpha",
        "Level-shift significance level",
        "number",
        D.shift_alpha,
        "A possible change in the average level is reported when the Pettitt "
        "test's p-value is at or below this (0.05 is the usual choice). Lower "
        "means fewer warnings.",
    ),
]

FIELD_KEYS = [f[1] for f in FIELDS]


def field_id(key: str) -> str:
    return f"forecast-set-{key}"


def _field_box(key, label, kind, default, help_text):
    input_style = {**styles["input"]} if "input" in styles else {}
    input_style.update({"width": "100%", "padding": "6px", "boxSizing": "border-box"})
    if kind == "number":
        control = dcc.Input(
            id=field_id(key),
            type="number",
            value=default,
            placeholder="automatic" if default is None else None,
            debounce=True,
            style=input_style,
        )
    else:
        control = dcc.Input(
            id=field_id(key),
            type="text",
            value=default,
            debounce=True,
            style=input_style,
        )
    return html.Div(
        [
            html.Label(label, style={**styles["dropdown_label"], "fontSize": "13px"}),
            control,
            html.Div(
                help_text,
                style={"fontSize": "11px", "color": COLORS["text_muted"], "marginTop": "2px"},
            ),
        ],
        style={"flex": "1 1 240px", "minWidth": "220px", "padding": "6px"},
    )


def create_advanced_settings():
    """Collapsible panel with every adjustable setting, pre-filled with defaults."""
    groups = []
    for group in dict.fromkeys(f[0] for f in FIELDS):
        boxes = [
            _field_box(key, label, kind, default, help_text)
            for g, key, label, kind, default, help_text in FIELDS
            if g == group
        ]
        groups.append(
            html.Div(
                [
                    html.Div(
                        group,
                        style={
                            "fontWeight": "bold",
                            "marginTop": "10px",
                            "color": COLORS["text_muted"],
                        },
                    ),
                    html.Div(boxes, style={"display": "flex", "flexWrap": "wrap"}),
                ]
            )
        )
    return html.Details(
        [
            html.Summary(
                "Advanced settings (optional): every default below can be changed",
                style={"cursor": "pointer", "fontWeight": "bold", "padding": "6px 0"},
            ),
            html.P(
                "These control how forecasts are tested and scored. The models themselves use "
                "their package defaults. Empty boxes use the default. Changes apply "
                "the next time you press Run Forecast.",
                style={"fontSize": "12px", "color": COLORS["text_muted"]},
            ),
            *groups,
        ],
        style={"margin": "12px 0", "padding": "6px 10px", "border": f"1px solid {COLORS['border']}", "borderRadius": "6px"},
    )
