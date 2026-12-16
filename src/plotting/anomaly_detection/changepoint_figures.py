"""
Figures/tables for regime change-points.

Default path is Pettitt only. CUSUM remains optional for parked/advanced callers.
"""

from __future__ import annotations

from dash import html
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, PLOTLY_FONT


def _as_plotly_x(value):
    """Plotly add_vline breaks on numpy.datetime64 (datetime+datetime mean)."""
    if value is None:
        return None
    return pd.Timestamp(value).to_pydatetime()


def create_changepoint_figure(
    times,
    values,
    *,
    pettitt: dict | None = None,
    cusum: dict | None = None,
    title: str = "Change-point detection",
    yaxis_title: str = "Value",
) -> go.Figure:
    y = np.asarray(values, dtype=float)
    x = np.asarray(times)
    fig = go.Figure(
        data=go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name="Series",
            line=dict(color=COLORS["primary"], width=1.5),
        )
    )

    for label, res, color, dash in [
        ("Pettitt", pettitt, COLORS.get("warning", "#e67e22"), "dash"),
        ("CUSUM", cusum, COLORS.get("danger", "#c0392b"), "dot"),
    ]:
        if not res or not res.get("ok") or res.get("time") is None:
            continue
        t = _as_plotly_x(res["time"])
        fig.add_vline(
            x=t,
            line_dash=dash,
            line_color=color,
            annotation_text=label,
            annotation_position="top",
        )

    # Segment means from Pettitt (primary regime estimate)
    if pettitt and pettitt.get("ok") and pettitt.get("index") is not None:
        idx = int(pettitt["index"])
        before = pettitt.get("mean_before")
        after = pettitt.get("mean_after")
        color = COLORS.get("warning", "#e67e22")
        if before == before:
            fig.add_trace(
                go.Scatter(
                    x=[x[0], x[idx]],
                    y=[before, before],
                    mode="lines",
                    name="Pettitt mean before",
                    line=dict(color=color, width=2, dash="dot"),
                )
            )
        if after == after and idx + 1 < len(x):
            fig.add_trace(
                go.Scatter(
                    x=[x[idx], x[-1]],
                    y=[after, after],
                    mode="lines",
                    name="Pettitt mean after",
                    line=dict(color=color, width=2, dash="dash"),
                )
            )

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=18, **PLOTLY_FONT)),
        xaxis_title="Date",
        yaxis_title=yaxis_title,
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def create_changepoint_summary(pettitt: dict | None, cusum: dict | None) -> html.Div:
    rows = []
    if pettitt:
        if pettitt.get("ok"):
            t = pettitt.get("time")
            t_str = t.strftime("%Y-%m-%d") if hasattr(t, "strftime") else str(t)
            rows.extend(
                [
                    ("Pettitt change date", t_str),
                    ("Pettitt p-value", f"{pettitt.get('p_value', float('nan')):.4g}"),
                    (
                        "Pettitt significant (α=0.05)",
                        "yes" if pettitt.get("significant_0_05") else "no",
                    ),
                    (
                        "Pettitt mean before → after",
                        f"{pettitt.get('mean_before', float('nan')):.4f} → "
                        f"{pettitt.get('mean_after', float('nan')):.4f}",
                    ),
                ]
            )
            n_series = pettitt.get("n_series")
            n_used = pettitt.get("n_used")
            if n_series and n_used and n_used < n_series:
                rows.append(
                    (
                        "Points used",
                        f"{n_used} of {n_series} (evenly thinned for speed)",
                    )
                )
            boot = pettitt.get("bootstrap") or {}
            if boot.get("ok"):
                rows.append(("Bootstrap samples", boot.get("n_boot")))
                if boot.get("p_value_asymptotic") is not None:
                    rows.append(
                        (
                            "Asymptotic p-value",
                            f"{boot.get('p_value_asymptotic', float('nan')):.4g}",
                        )
                    )
                t_ci = boot.get("time_ci") or {}
                if t_ci.get("lo") is not None:
                    rows.append(
                        (
                            f"Change-date CI ({int(100 * float(t_ci.get('level', 0.95)))}%)",
                            f"{t_ci.get('lo')} → {t_ci.get('hi')}",
                        )
                    )
                else:
                    idx_ci = boot.get("index_ci") or {}
                    if idx_ci.get("lo") is not None:
                        rows.append(
                            (
                                f"Change-index CI ({int(100 * float(idx_ci.get('level', 0.95)))}%)",
                                f"{idx_ci.get('lo')} → {idx_ci.get('hi')}",
                            )
                        )
        else:
            rows.append(("Pettitt", pettitt.get("message") or "unavailable"))

    if cusum:
        if cusum.get("ok"):
            t = cusum.get("time")
            t_str = t.strftime("%Y-%m-%d") if hasattr(t, "strftime") else str(t)
            rows.extend(
                [
                    ("CUSUM peak date", t_str),
                    ("CUSUM peak value", f"{cusum.get('cusum_peak', float('nan')):.4g}"),
                    (
                        "CUSUM mean before → after",
                        f"{cusum.get('mean_before', float('nan')):.4f} → "
                        f"{cusum.get('mean_after', float('nan')):.4f}",
                    ),
                ]
            )
        else:
            rows.append(("CUSUM", cusum.get("message") or "unavailable"))

    if not rows:
        return html.Div(
            "Change-point results unavailable.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )

    body = [
        html.Tr(
            [
                html.Td(
                    k,
                    style={
                        "padding": "8px",
                        "border": f"1px solid {COLORS['border']}",
                        "fontWeight": "bold",
                        "fontFamily": FONT_FAMILY,
                        "width": "45%",
                    },
                ),
                html.Td(
                    str(v),
                    style={
                        "padding": "8px",
                        "border": f"1px solid {COLORS['border']}",
                        "fontFamily": FONT_FAMILY,
                    },
                ),
            ]
        )
        for k, v in rows
    ]
    return html.Div(
        [
            html.H4(
                "Regime change-points",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                "Pettitt locates a possible mean-level shift (regime change), "
                "distinct from point outliers above. The p-value assumes independent "
                "readings; daily groundwater is autocorrelated, so read it as "
                "\"a shift exists\", not exact significance.",
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(html.Tbody(body), style={"width": "100%", "borderCollapse": "collapse"}),
        ],
        style={"marginTop": "20px", "fontFamily": FONT_FAMILY},
    )
