"""
Plotly figure builders for forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, PLOTLY_FONT
from src.utils.seasons import SEASON_COLORS, add_season_backgrounds, season_hover_html

from .constants import HISTORY_PLOT_DAYS, INTERVAL_LOWER_Q, INTERVAL_UPPER_Q


def create_forecast_figure(result: dict, show_seasons: bool = True) -> go.Figure:
    """Plot history, hold-out observations, test predictions, and forward forecast."""
    daily = result["daily"]
    test = result["test"]
    pred_test = result["pred_test"]
    forward = result["forward"]
    model = result["model"]
    well = result["well"]

    fig = go.Figure()

    start = daily.index[-1] - pd.Timedelta(days=HISTORY_PLOT_DAYS)
    hist = daily.loc[daily.index >= start]

    if show_seasons and len(hist):
        season_index = hist.index.append(forward.index)
        add_season_backgrounds(fig, season_index, opacity=0.07)

    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist["level"],
            mode="lines",
            name="Observed",
            line=dict(color=COLORS["text"], width=1.5),
            customdata=season_hover_html(hist.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Level: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=test.index,
            y=test["level"],
            mode="lines+markers",
            name="Hold-out observed",
            line=dict(color=COLORS["success"], width=2),
            marker=dict(size=5),
            customdata=season_hover_html(test.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Observed: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=pred_test.index,
            y=pred_test.values,
            mode="lines+markers",
            name=f"{model} (hold-out forecast)",
            line=dict(color=COLORS["warning"], width=2, dash="dash"),
            marker=dict(size=5),
            hovertemplate="%{x|%Y-%m-%d}<br>Hold-out forecast: %{y:.3f}<extra></extra>",
        )
    )

    lower = result.get("forward_lower")
    upper = result.get("forward_upper")
    if (
        lower is not None
        and upper is not None
        and len(lower)
        and lower.notna().any()
        and upper.notna().any()
    ):
        coverage_pct = int(round((INTERVAL_UPPER_Q - INTERVAL_LOWER_Q) * 100))
        fig.add_trace(
            go.Scatter(
                x=list(upper.index) + list(lower.index[::-1]),
                y=list(upper.values) + list(lower.values[::-1]),
                fill="toself",
                fillcolor="rgba(52, 152, 219, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name=f"{coverage_pct}% lead-time residual interval",
                showlegend=True,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=forward.index,
            y=forward.values,
            mode="lines+markers",
            name=f"{model} (forward forecast)",
            line=dict(color=COLORS["primary"], width=2),
            marker=dict(size=5),
            customdata=season_hover_html(forward.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Forward forecast: %{y:.3f}<br>"
                "Season: %{customdata}<extra></extra>"
            ),
        )
    )

    if len(daily):
        fig.add_vline(
            x=daily.index[-1],
            line_dash="dot",
            line_color="#7f8c8d",
            annotation_text="Forecast origin",
            annotation_position="top left",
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
        title=dict(
            text=f"Groundwater Forecast — {well} ({model})",
            x=0.5,
            font=dict(size=20, **PLOTLY_FONT),
        ),
        xaxis_title="Date",
        yaxis_title="Groundwater level",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=580,
        margin=dict(l=60, r=30, t=70, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def create_reliability_figure(reliability: dict) -> go.Figure:
    """Reliability diagram: forecast probability vs observed frequency."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect reliability",
            line=dict(color="#95a5a6", dash="dash", width=1.5),
        )
    )

    fmean = np.asarray(reliability.get("forecast_mean", []), dtype=float)
    ofreq = np.asarray(reliability.get("observed_freq", []), dtype=float)
    counts = np.asarray(reliability.get("counts", []), dtype=float)
    mask = np.isfinite(fmean) & np.isfinite(ofreq) & (counts > 0)

    if np.any(mask):
        sizes = 10 + 40 * (counts[mask] / max(counts[mask].max(), 1.0))
        fig.add_trace(
            go.Scatter(
                x=fmean[mask],
                y=ofreq[mask],
                mode="markers+lines",
                name="Reliability",
                marker=dict(
                    size=sizes,
                    color=COLORS["primary"],
                    line=dict(width=1, color=COLORS["text"]),
                ),
                text=[f"n={int(c)}" for c in counts[mask]],
                hovertemplate=(
                    "Forecast p: %{x:.3f}<br>Observed freq: %{y:.3f}<br>"
                    "%{text}<extra></extra>"
                ),
            )
        )

    n = int(reliability.get("n", 0) or 0)
    fig.update_layout(
        title=dict(
            text=f"Reliability diagram (drought event, n={n})",
            x=0.5,
            font=dict(size=16, **PLOTLY_FONT),
        ),
        xaxis_title="Forecast probability",
        yaxis_title="Observed frequency",
        xaxis=dict(range=[-0.02, 1.02]),
        yaxis=dict(range=[-0.02, 1.02]),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_lead_skill_figure(lead_skill: dict) -> go.Figure:
    """Lead-time RMSE for model vs persistence and seasonal-naive."""
    fig = go.Figure()
    leads = np.asarray(lead_skill.get("lead", []), dtype=float)
    if leads.size == 0:
        fig.update_layout(
            title="Lead-time skill unavailable",
            template="plotly_white",
            height=360,
            font=PLOTLY_FONT,
        )
        return fig

    series = [
        ("rmse_model", "Model", COLORS["primary"]),
        ("rmse_persistence", "Persistence", COLORS["warning"]),
        ("rmse_seasonal_naive", "Seasonal naive", COLORS["success"]),
    ]
    for key, name, color in series:
        y = np.asarray(lead_skill.get(key, []), dtype=float)
        fig.add_trace(
            go.Scatter(
                x=leads,
                y=y,
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2),
                marker=dict(size=5),
                hovertemplate=f"Lead %{{x}}<br>{name} RMSE: %{{y:.4f}}<extra></extra>",
            )
        )

    n_folds = lead_skill.get("n_folds", "—")
    fig.update_layout(
        title=dict(
            text=f"Lead-time RMSE vs baselines ({n_folds} folds)",
            x=0.5,
            font=dict(size=16, **PLOTLY_FONT),
        ),
        xaxis_title="Lead time (days)",
        yaxis_title="RMSE",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
