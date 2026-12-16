"""
Plotly figure builders for drought indices.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, PLOTLY_FONT
from src.utils.seasons import SEASON_COLORS, add_season_backgrounds, season_hover_html

from .constants import SEVERITY_BANDS


def create_index_figure(
    index: pd.Series, title: str, show_seasons: bool = True
) -> go.Figure:
    """Create a standardised-index time series with severity bands and NZ seasons."""
    fig = go.Figure()
    clean = index.dropna()

    y_min = float(min(clean.min(), -2.5)) if len(clean) else -3.0
    y_max = float(max(clean.max(), 2.5)) if len(clean) else 3.0

    if show_seasons and len(clean):
        add_season_backgrounds(fig, clean.index, opacity=0.07)

    for y0, y1, color, _label in SEVERITY_BANDS:
        fig.add_hrect(
            y0=max(y0, y_min - 0.5),
            y1=min(y1, y_max + 0.5),
            fillcolor=color,
            line_width=0,
            annotation_text="",
            layer="below",
        )

    hover_seasons = season_hover_html(clean.index) if len(clean) else []

    fig.add_trace(
        go.Scatter(
            x=clean.index,
            y=clean.values,
            mode="lines",
            name="Index",
            line=dict(color=COLORS["text"], width=2),
            customdata=hover_seasons,
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>"
                "Index: %{y:.2f}<br>"
                "Season: %{customdata}<extra></extra>"
            ),
        )
    )

    for threshold, dash in [
        (-2.0, "dot"),
        (-1.5, "dash"),
        (-1.0, "dash"),
        (0.0, "solid"),
        (1.0, "dash"),
        (1.5, "dash"),
        (2.0, "dot"),
    ]:
        fig.add_hline(
            y=threshold,
            line_dash=dash,
            line_color="#7f8c8d",
            line_width=1 if threshold != 0 else 1.5,
            opacity=0.7,
        )

    for season, color in SEASON_COLORS.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=f"NZ {season}",
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=20, **PLOTLY_FONT)),
        xaxis_title="Date",
        yaxis_title="Standardised index",
        yaxis=dict(range=[y_min - 0.2, y_max + 0.2], zeroline=True),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=560,
        margin=dict(l=60, r=30, t=70, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def create_heatmap_figure(matrix: pd.DataFrame, title: str) -> go.Figure:
    """Year × month heatmap of the drought index."""
    if matrix is None or matrix.empty:
        fig = go.Figure()
        fig.update_layout(
            title=title,
            template="plotly_white",
            annotations=[
                dict(
                    text="Not enough data for monthly heatmap",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                )
            ],
        )
        return fig

    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    cols = [c for c in range(1, 13) if c in matrix.columns]
    z = matrix[cols].values
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[month_labels[c - 1] for c in cols],
            y=matrix.index.astype(str).tolist(),
            colorscale="RdYlBu",
            zmid=0,
            colorbar=dict(title="Index"),
            hovertemplate="Year %{y}<br>%{x}<br>Index %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=18, **PLOTLY_FONT)),
        xaxis_title="Month",
        yaxis_title="Year",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig
