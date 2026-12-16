"""
Figures/tables for rainfall–groundwater response tab.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from dash import html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, PLOTLY_FONT


def response_correlation_figure(result: dict) -> go.Figure:
    xcorr = result.get("cross_correlation") or {}
    lags = np.asarray(xcorr.get("lags", []), dtype=float)
    corr = np.asarray(xcorr.get("correlation", []), dtype=float)
    fig = go.Figure(
        data=go.Scatter(
            x=lags,
            y=corr,
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2),
            marker=dict(size=5),
            hovertemplate="Lag %{x} d<br>r=%{y:.3f}<extra></extra>",
        )
    )
    peak = xcorr.get("peak_lag")
    if peak is not None and np.isfinite(xcorr.get("peak_correlation", np.nan)):
        fig.add_vline(
            x=peak,
            line_dash="dash",
            line_color=COLORS["warning"],
            annotation_text=f"peak lag={peak}d",
        )
    fig.update_layout(
        title=dict(
            text=f"Rainfall → {result.get('well')} cross-correlation by lag",
            x=0.5,
            font=dict(size=18, **PLOTLY_FONT),
        ),
        xaxis_title="Lag (days; positive = level after rain)",
        yaxis_title="Pearson r",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig


def response_series_figure(result: dict) -> go.Figure:
    """Daily rainfall bars + groundwater level for visual context."""
    daily = result.get("daily")
    fig = go.Figure()
    if daily is None or len(daily) == 0:
        fig.update_layout(
            title="Daily series unavailable",
            template="plotly_white",
            font=PLOTLY_FONT,
            height=360,
        )
        return fig

    fig.add_trace(
        go.Bar(
            x=daily.index,
            y=daily["rain"],
            name="Rainfall (mm)",
            marker_color=COLORS.get("info", "#3498db"),
            opacity=0.55,
            yaxis="y2",
            hovertemplate="%{x|%Y-%m-%d}<br>rain=%{y:.1f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["level"],
            name=str(result.get("well", "Level")),
            mode="lines",
            line=dict(color=COLORS["primary"], width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>level=%{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Daily rainfall and {result.get('well')} level",
            x=0.5,
            font=dict(size=18, **PLOTLY_FONT),
        ),
        xaxis_title="Date",
        yaxis=dict(title="Groundwater level (m)", side="left"),
        yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", showgrid=False),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=60, t=60, b=50),
        legend=dict(orientation="h", y=1.08),
        barmode="overlay",
    )
    return fig


def response_summary_table(result: dict) -> html.Div:
    if not result.get("ok"):
        return html.Div(
            result.get("message", "Response analysis unavailable."),
            style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
        )
    xcorr = result["cross_correlation"]
    cum = result.get("cumulative") or {}
    best = cum.get("best") or {}
    rows = [
        ("Well", result.get("well")),
        ("Daily overlap", result.get("n_days")),
        ("Period", f"{result.get('date_start')} → {result.get('date_end')}"),
        ("Peak lag (days)", xcorr.get("peak_lag")),
        ("Peak correlation", _fmt(xcorr.get("peak_correlation"))),
        ("Best cum-rain window (days)", best.get("window_days")),
        ("Best cum-rain correlation", _fmt(best.get("correlation"))),
        ("Wet-day rain threshold (mm)", _fmt(result.get("wet_day_threshold_mm"), 2)),
        ("Wet days", result.get("n_wet_days")),
    ]
    body = [
        html.Tr(
            [
                html.Td(k, style=_td(True)),
                html.Td(str(v), style=_td(False)),
            ]
        )
        for k, v in rows
    ]
    return html.Div(
        [
            html.H4(
                "Rainfall–groundwater response",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                result.get("interpretation_note", ""),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(html.Tbody(body), style={"width": "100%", "borderCollapse": "collapse"}),
        ],
        style={"marginTop": "12px", "fontFamily": FONT_FAMILY},
    )


def _fmt(v, digits=4):
    try:
        x = float(v)
        if x != x:
            return "n/a"
        return f"{x:.{digits}f}"
    except Exception:
        return "n/a"


def _td(bold: bool):
    return {
        "padding": "8px 10px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
        "fontWeight": "bold" if bold else "normal",
        "width": "45%" if bold else "55%",
    }
