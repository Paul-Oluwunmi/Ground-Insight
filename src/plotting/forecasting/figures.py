"""
Plotly figure builders for forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, PLOTLY_FONT
from src.utils.seasons import SEASON_COLORS, add_season_backgrounds, season_hover_html

from .constants import model_label
from .settings import resolve

# Colours for the multi-model validation overlay (click legend to show/hide).
_COMPARE_COLORS = {
    "persistence": "#7f8c8d",
    "seasonal_naive": "#16a085",
    "ar1": "#2980b9",
    "sarimax": "#8e44ad",
    "random_forest": "#e67e22",
}
_PLOT_MAX_TRAIN_POINTS = 2500


def _xy(index, values):
    """Datetime + float arrays for Plotly (avoids slow pandas object paths)."""
    x = np.asarray(pd.DatetimeIndex(index))
    y = np.asarray(values, dtype=float)
    return x, y


def _thin_xy(x: np.ndarray, y: np.ndarray, max_points: int = _PLOT_MAX_TRAIN_POINTS):
    """Evenly thin a long series for interactive plotting (same idea as static plots)."""
    n = len(x)
    if n <= max_points:
        return x, y
    step = max(1, n // max_points)
    return x[::step], y[::step]


def _season_range(*indexes) -> pd.DatetimeIndex:
    """Continuous daily index spanning all given datetime indexes (for NZ season strips)."""
    ends = []
    for idx in indexes:
        if idx is None or len(idx) == 0:
            continue
        di = pd.DatetimeIndex(idx)
        ends.append((di.min(), di.max()))
    if not ends:
        return pd.DatetimeIndex([])
    start = min(a for a, _ in ends)
    stop = max(b for _, b in ends)
    return pd.date_range(start, stop, freq="D")


def _add_nz_season_legend(fig: go.Figure) -> None:
    for season, color in SEASON_COLORS.items():
        fig.add_trace(
            go.Scattergl(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=f"NZ {season}",
                hoverinfo="skip",
            )
        )


def create_forecast_figure(result: dict, show_seasons: bool = True) -> go.Figure:
    """Plot training, validation, model forecast on validation, and forward forecast."""
    daily = result["daily"]
    train = result.get("train")
    test = result["test"]
    pred_test = result["pred_test"]
    forward = result["forward"]
    model = model_label(result["model"])
    well = result["well"]
    settings = resolve(result.get("settings"))

    fig = go.Figure()

    # Training = observed days used to fit the validation run (clipped for the plot).
    if train is not None and len(train):
        t_end = train.index[-1]
        start = t_end - pd.Timedelta(days=settings.history_days)
        hist = train.loc[train.index >= start]
    else:
        start = daily.index[-1] - pd.Timedelta(days=settings.history_days)
        hist = daily.loc[daily.index >= start]
        t_end = hist.index[-1] if len(hist) else daily.index[-1]

    # Cover training → validation → forecast origin → forward horizon.
    if show_seasons and len(hist):
        add_season_backgrounds(
            fig,
            _season_range(hist.index, test.index, forward.index),
            opacity=0.07,
        )

    hx, hy = _thin_xy(*_xy(hist.index, hist["level"]))
    fig.add_trace(
        go.Scattergl(
            x=hx,
            y=hy,
            mode="lines",
            name="Training",
            line=dict(color="#111111", width=1.5),
            customdata=season_hover_html(pd.DatetimeIndex(hx)),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Training: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    vx, vy = _xy(test.index, test["level"])
    fig.add_trace(
        go.Scattergl(
            x=vx,
            y=vy,
            mode="lines+markers",
            name="Validation",
            line=dict(color="#c0392b", width=2),
            marker=dict(size=5),
            customdata=season_hover_html(test.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Validation: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    px, py = _xy(pred_test.index, pred_test.to_numpy(dtype=float))
    fig.add_trace(
        go.Scattergl(
            x=px,
            y=py,
            mode="lines+markers",
            name=model,
            line=dict(color=COLORS["warning"], width=2, dash="dash"),
            marker=dict(size=5),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{model}: %{{y:.3f}}<extra></extra>",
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
        coverage_pct = int(round(settings.interval_coverage * 100))
        ux = np.asarray(pd.DatetimeIndex(upper.index))
        lx = np.asarray(pd.DatetimeIndex(lower.index))
        uy = np.asarray(upper.to_numpy(dtype=float))
        ly = np.asarray(lower.to_numpy(dtype=float))
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([ux, lx[::-1]]),
                y=np.concatenate([uy, ly[::-1]]),
                fill="toself",
                fillcolor="rgba(52, 152, 219, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name=f"{coverage_pct}% prediction interval",
                showlegend=True,
            )
        )

    fx, fy = _xy(forward.index, forward.to_numpy(dtype=float))
    fig.add_trace(
        go.Scattergl(
            x=fx,
            y=fy,
            mode="lines+markers",
            name="Forecast",
            line=dict(color=COLORS["primary"], width=2),
            marker=dict(size=5),
            customdata=season_hover_html(forward.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Forecast: %{y:.3f}<br>"
                "Season: %{customdata}<extra></extra>"
            ),
        )
    )

    fig.add_vline(
        x=t_end,
        line_dash="dot",
        line_color="#7f8c8d",
        annotation_text="Validation origin",
        annotation_position="top left",
    )
    if len(daily):
        fig.add_vline(
            x=daily.index[-1],
            line_dash="dot",
            line_color="#95a5a6",
            annotation_text="Forecast origin",
            annotation_position="top right",
        )

    for shift in result.get("level_shifts") or []:
        when = pd.Timestamp(shift["date"])
        if when >= start:
            fig.add_vline(
                x=when,
                line_dash="dash",
                line_color=COLORS["danger"],
                annotation_text="Possible level shift",
                annotation_position="bottom left",
            )

    if show_seasons:
        _add_nz_season_legend(fig)

    fig.update_layout(
        title=dict(
            text=f"Groundwater Forecast — {well} ({model})",
            x=0.5,
            y=0.98,
            yanchor="top",
            pad=dict(b=28),
            font=dict(size=20, **PLOTLY_FONT),
        ),
        xaxis_title="Date",
        yaxis_title="Groundwater level (m) — daily mean",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=620,
        margin=dict(l=60, r=30, t=130, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
        ),
        hovermode="x unified",
    )
    return fig


def create_comparison_overlay_figure(
    comparison: dict, show_seasons: bool = True
) -> go.Figure:
    """
    Overlay all models on one validation window (vrai-group style).

    Legend entries can be clicked to show or hide each series.
    """
    train = comparison["train"]
    test = comparison["test"]
    forecasts = comparison.get("forecasts") or {}
    well = comparison["well"]
    settings = resolve(comparison.get("settings"))
    daily = comparison.get("daily")

    fig = go.Figure()
    t_end = train.index[-1]
    start = t_end - pd.Timedelta(days=settings.history_days)
    hist = train.loc[train.index >= start]

    if show_seasons and len(hist):
        add_season_backgrounds(
            fig,
            _season_range(hist.index, test.index),
            opacity=0.07,
        )

    hx, hy = _thin_xy(*_xy(hist.index, hist["level"]))
    fig.add_trace(
        go.Scattergl(
            x=hx,
            y=hy,
            mode="lines",
            name="Training",
            line=dict(color="#111111", width=1.8),
            customdata=season_hover_html(pd.DatetimeIndex(hx)),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Training: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    vx, vy = _xy(test.index, test["level"])
    fig.add_trace(
        go.Scattergl(
            x=vx,
            y=vy,
            mode="lines+markers",
            name="Validation",
            line=dict(color="#c0392b", width=2.5),
            marker=dict(size=6),
            customdata=season_hover_html(test.index),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Validation: %{y:.3f}<br>Season: %{customdata}<extra></extra>"
            ),
        )
    )

    for name, pred in forecasts.items():
        color = _COMPARE_COLORS.get(name, COLORS["primary"])
        px, py = _xy(pred.index, pred.to_numpy(dtype=float))
        label = model_label(name)
        fig.add_trace(
            go.Scattergl(
                x=px,
                y=py,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=5),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: %{{y:.3f}}<extra></extra>",
                legendgroup=name,
            )
        )

    fig.add_vline(
        x=t_end,
        line_dash="dot",
        line_color="#7f8c8d",
        annotation_text="Validation origin",
        annotation_position="top left",
    )
    # Last observed day (end of the validation window on this hold-out).
    if daily is not None and len(daily):
        fig.add_vline(
            x=daily.index[-1],
            line_dash="dot",
            line_color="#95a5a6",
            annotation_text="Forecast origin",
            annotation_position="top right",
        )

    if show_seasons:
        _add_nz_season_legend(fig)

    fig.update_layout(
        title=dict(
            text=f"Model comparison — {well}",
            x=0.5,
            y=0.98,
            yanchor="top",
            pad=dict(b=28),
            font=dict(size=20, **PLOTLY_FONT),
        ),
        xaxis_title="Date",
        yaxis_title="Groundwater level (m) — daily mean",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=620,
        margin=dict(l=60, r=30, t=130, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.9)",
        ),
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
