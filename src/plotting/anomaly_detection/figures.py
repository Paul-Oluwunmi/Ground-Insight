"""
Plotly figures for anomaly detection — upper/lower threshold bands + selectable points.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, PLOTLY_FONT

from .constants import (
    CORE_METHODS,
    LINE_COLORS,
    METHOD_COLORS,
    METHOD_SYMBOLS,
    PRIMARY_METHOD,
    SIDE_COLORS,
)


def create_anomaly_figure(
    times,
    values,
    result: dict,
    title: str,
    yaxis_title: str = "Value",
    methods: Optional[List[str]] = None,
    event_rows: Optional[List[dict]] = None,
) -> go.Figure:
    """Series with upper/lower threshold bands and selectable anomaly markers."""
    y = np.asarray(values, dtype=float)
    x = np.asarray(times)
    masks = result["masks"]
    stats = result["stats"]
    show_methods = methods or list(CORE_METHODS)

    combined = np.zeros(len(y), dtype=bool)
    for m in show_methods:
        if m in masks:
            combined |= masks[m]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=x[~combined],
            y=y[~combined],
            mode="markers",
            name="Within threshold",
            marker=dict(color=LINE_COLORS["within"], size=4, opacity=0.7),
            customdata=np.arange(len(y))[~combined],
        )
    )

    # Prefer explicit UPPER/LOWER from event rows when available
    if event_rows:
        by_side = {"UPPER": [], "LOWER": [], "JUMP": []}
        for row in event_rows:
            side = row.get("Side", "UPPER")
            by_side.setdefault(side, []).append(row)
        for side, rows in by_side.items():
            if not rows:
                continue
            idxs = [int(r["index"]) for r in rows]
            badges = [r.get("Badge", side) for r in rows]
            ids = [r.get("id", str(i)) for i, r in zip(idxs, rows)]
            fig.add_trace(
                go.Scattergl(
                    x=x[idxs],
                    y=y[idxs],
                    mode="markers",
                    name=f"{side} anomaly",
                    marker=dict(
                        color=SIDE_COLORS.get(side, COLORS["danger"]),
                        size=9,
                        symbol="diamond" if side != "JUMP" else "cross",
                        opacity=0.9,
                        line=dict(width=1, color="white"),
                    ),
                    text=badges,
                    customdata=np.column_stack([idxs, ids]),
                    hovertemplate=(
                        "%{x}<br>%{y:.3f}<br>%{text}"
                        "<extra>" + side + "</extra>"
                    ),
                )
            )
    else:
        for method_name in show_methods:
            method_mask = masks.get(method_name)
            if method_mask is None or not np.any(method_mask):
                continue
            fig.add_trace(
                go.Scattergl(
                    x=x[method_mask],
                    y=y[method_mask],
                    mode="markers",
                    name=method_name,
                    marker=dict(
                        color=METHOD_COLORS.get(method_name, COLORS["danger"]),
                        size=7,
                        symbol=METHOD_SYMBOLS.get(method_name, "circle"),
                        opacity=0.85,
                    ),
                    visible=True if method_name == PRIMARY_METHOD else "legendonly",
                )
            )

    legend_lines = []

    # Classic red ±2σ when Z-Score is selected
    if "Z-Score" in show_methods:
        mean_y = stats["mean"]
        std_y = stats["std"]
        z_thr = stats["z_threshold"]
        if std_y > 0:
            fig.add_hline(
                y=mean_y + z_thr * std_y,
                line_dash="dash",
                line_color=LINE_COLORS["zscore"],
                line_width=2,
                annotation_text=f"Upper +{z_thr:g}σ",
                annotation_position="top left",
            )
            fig.add_hline(
                y=mean_y - z_thr * std_y,
                line_dash="dash",
                line_color=LINE_COLORS["zscore"],
                line_width=2,
                annotation_text=f"Lower −{z_thr:g}σ",
                annotation_position="bottom left",
            )
            legend_lines.append(
                (f"±{z_thr:g}σ (Z-Score)", LINE_COLORS["zscore"], "dash")
            )

    # Green Modified-Z fences when that method is selected
    if "Modified Z-Score" in show_methods:
        mz_upper = stats.get("mz_upper")
        mz_lower = stats.get("mz_lower")
        if mz_upper == mz_upper and mz_lower == mz_lower:
            fig.add_hline(
                y=mz_upper,
                line_dash="dash",
                line_color=LINE_COLORS["modified_z"],
                line_width=2,
                annotation_text="Upper Modified Z",
                annotation_position="top right",
            )
            fig.add_hline(
                y=mz_lower,
                line_dash="dash",
                line_color=LINE_COLORS["modified_z"],
                line_width=2,
                annotation_text="Lower Modified Z",
                annotation_position="bottom right",
            )
            legend_lines.append(
                ("Modified Z fence", LINE_COLORS["modified_z"], "dash")
            )

    fig.add_hline(
        y=stats["mean"], line_dash="dot", line_color=LINE_COLORS["mean"]
    )
    legend_lines.append(("Mean", LINE_COLORS["mean"], "dot"))

    for name, color, dash in legend_lines:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=color, dash=dash, width=2),
                name=name,
                showlegend=True,
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=18, **PLOTLY_FONT)),
        xaxis_title="Date",
        yaxis_title=yaxis_title,
        template="plotly_white",
        font=PLOTLY_FONT,
        height=520,
        margin=dict(l=60, r=180, t=70, b=50),
        legend=dict(x=1.02, y=1, xanchor="left", yanchor="top"),
        hovermode="closest",
        clickmode="event+select",
        dragmode="select",
    )
    return fig
