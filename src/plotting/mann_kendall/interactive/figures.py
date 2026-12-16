"""Plotly figures for Interactive Mann-Kendall."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from src.utils.seasons import SEASON_COLORS, add_season_backgrounds, season_hover_html

from .mk_extended import SenSlopeFit
from .styles import COLORS, PLOTLY_FONT

_PLOT_MAX_POINTS = 2500


def _thin(series: pd.Series, max_points: int = _PLOT_MAX_POINTS) -> pd.Series:
    n = len(series)
    if n <= max_points:
        return series
    step = max(1, n // max_points)
    return series.iloc[::step]


def create_level_figure(
    series: pd.Series,
    well: str,
    *,
    show_rolling: bool = True,
    rolling_window: int = 7,
    sen_fit: Optional[SenSlopeFit] = None,
) -> go.Figure:
    """
    Plot raw groundwater levels (always).

    Optionally overlay the rolling mean used in computation and a Sen’s slope line.
    """
    fig = go.Figure()
    clean = series.dropna()
    if clean.empty:
        fig.update_layout(
            title=f"Groundwater level — {well}",
            template="plotly_white",
            font=PLOTLY_FONT,
            height=420,
            annotations=[
                dict(
                    text="No level data for this well.",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(color=COLORS["danger"], size=14),
                )
            ],
        )
        return fig

    plot_s = _thin(clean)
    add_season_backgrounds(fig, clean.index, opacity=0.07)

    fig.add_trace(
        go.Scattergl(
            x=plot_s.index,
            y=plot_s.to_numpy(dtype=float),
            mode="lines",
            name="Raw level",
            line=dict(color=COLORS["text"], width=1.4),
            customdata=season_hover_html(pd.DatetimeIndex(plot_s.index)),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Raw: %{y:.3f}<br>"
                "Season: %{customdata}<extra></extra>"
            ),
        )
    )

    if show_rolling and rolling_window and rolling_window > 1:
        rolled = clean.rolling(window=int(rolling_window), center=False).mean().dropna()
        if len(rolled):
            plot_r = _thin(rolled)
            fig.add_trace(
                go.Scattergl(
                    x=plot_r.index,
                    y=plot_r.to_numpy(dtype=float),
                    mode="lines",
                    name=f"{int(rolling_window)}-day rolling mean",
                    line=dict(color=COLORS["primary"], width=2),
                    hovertemplate=(
                        f"%{{x|%Y-%m-%d}}<br>{int(rolling_window)}-day mean: "
                        "%{y:.3f}<extra></extra>"
                    ),
                )
            )

    if sen_fit is not None:
        idx = sen_fit["index"]
        n = len(idx)
        if n >= 2:
            slope = float(sen_fit["slope"])
            intercept = float(sen_fit["intercept"])
            y0 = intercept
            y1 = slope * (n - 1) + intercept
            mm_year = sen_fit.get("mm_year")
            if mm_year is not None:
                sen_name = f"Sen’s slope ({mm_year:+.1f} mm/year)"
                hover_rate = f"{mm_year:+.1f} mm/year"
            else:
                sen_name = "Sen’s slope"
                hover_rate = "n/a"
            fig.add_trace(
                go.Scattergl(
                    x=[idx[0], idx[-1]],
                    y=[y0, y1],
                    mode="lines",
                    name=sen_name,
                    line=dict(color=COLORS["warning"], width=2.5, dash="dash"),
                    hovertemplate=(
                        "%{x|%Y-%m-%d}<br>Sen’s slope: %{y:.3f} m<br>"
                        f"Rate: {hover_rate}<extra></extra>"
                    ),
                )
            )

    for season, color in SEASON_COLORS.items():
        fig.add_trace(
            go.Scattergl(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=season,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Groundwater level — {well}",
            x=0.5,
            y=0.98,
            font=dict(size=18, **PLOTLY_FONT),
        ),
        xaxis_title="Date",
        yaxis_title="Groundwater level (m)",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=500,
        margin=dict(l=60, r=30, t=110, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.10,
            x=0,
            xanchor="left",
            font=dict(size=12),
            itemwidth=40,
            itemsizing="constant",
            tracegroupgap=24,
            entrywidth=160,
            entrywidthmode="pixels",
            bgcolor="rgba(255,255,255,0)",
        ),
        hovermode="x unified",
    )
    return fig


def empty_figure(message: str = "Run analysis to see the level plot.") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(color=COLORS["text_hint"], size=14),
            )
        ],
    )
    return fig
