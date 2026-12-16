"""
Plotly figures for multivariate analysis tab.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, PLOTLY_FONT


def correlation_heatmap(result: dict) -> go.Figure:
    cols = result.get("columns") or []
    corr = np.asarray(result.get("correlation"), dtype=float)
    pvals = np.asarray(result.get("p_values"), dtype=float)

    text = []
    for i in range(len(cols)):
        row = []
        for j in range(len(cols)):
            r = corr[i, j]
            pv = pvals[i, j] if pvals.size else float("nan")
            if not np.isfinite(r):
                row.append("n/a")
            elif i == j:
                row.append("1.00")
            else:
                stars = ""
                if np.isfinite(pv):
                    if pv < 0.001:
                        stars = "***"
                    elif pv < 0.01:
                        stars = "**"
                    elif pv < 0.05:
                        stars = "*"
                row.append(f"{r:.2f}{stars}")
        text.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=corr,
            x=cols,
            y=cols,
            text=text,
            texttemplate="%{text}",
            colorbar=dict(title="r"),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            hovertemplate="%{y} vs %{x}<br>r=%{z:.3f}<extra></extra>",
        )
    )
    method = result.get("method", "pearson")
    fig.update_layout(
        title=dict(
            text=f"Correlation matrix ({method})",
            x=0.5,
            font=dict(size=18, **PLOTLY_FONT),
        ),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=max(420, 60 * len(cols) + 160),
        margin=dict(l=80, r=40, t=60, b=80),
    )
    return fig


def pca_scree_figure(pca: dict) -> go.Figure:
    ratios = np.asarray(pca.get("explained_variance_ratio"), dtype=float)
    cum = np.asarray(pca.get("cumulative_variance_ratio"), dtype=float)
    x = list(range(1, len(ratios) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x,
            y=ratios,
            name="Explained variance",
            marker_color=COLORS["primary"],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=cum,
            name="Cumulative",
            mode="lines+markers",
            line=dict(color=COLORS["warning"], width=2),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title=dict(text="PCA scree plot", x=0.5, font=dict(size=18, **PLOTLY_FONT)),
        xaxis_title="Principal component",
        yaxis=dict(title="Explained variance ratio", range=[0, max(1.0, float(np.nanmax(ratios)) * 1.1 if len(ratios) else 1)]),
        yaxis2=dict(
            title="Cumulative",
            overlaying="y",
            side="right",
            range=[0, 1.05],
        ),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=60, r=60, t=70, b=50),
    )
    return fig


def pca_loadings_figure(pca: dict) -> go.Figure:
    loadings = np.asarray(pca.get("loadings"), dtype=float)
    cols = pca.get("columns") or []
    if loadings.size == 0 or loadings.shape[1] < 1:
        fig = go.Figure()
        fig.update_layout(title="PCA loadings unavailable", template="plotly_white", font=PLOTLY_FONT)
        return fig

    pc1 = loadings[:, 0]
    pc2 = loadings[:, 1] if loadings.shape[1] > 1 else np.zeros_like(pc1)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pc1,
            y=pc2,
            mode="markers+text",
            text=cols,
            textposition="top center",
            marker=dict(size=10, color=COLORS["primary"]),
            hovertemplate="%{text}<br>PC1=%{x:.3f}<br>PC2=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dot", line_color="#95a5a6")
    fig.add_hline(y=0, line_dash="dot", line_color="#95a5a6")
    fig.update_layout(
        title=dict(text="PCA loadings (PC1 vs PC2)", x=0.5, font=dict(size=18, **PLOTLY_FONT)),
        xaxis_title="PC1 loading",
        yaxis_title="PC2 loading",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=420,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig


def regression_residual_figure(fit: dict) -> go.Figure:
    fitted = np.asarray(fit.get("fitted"), dtype=float)
    resid = np.asarray(fit.get("residuals"), dtype=float)
    fig = go.Figure(
        data=go.Scatter(
            x=fitted,
            y=resid,
            mode="markers",
            marker=dict(size=6, color=COLORS["primary"], opacity=0.7),
            hovertemplate="Fitted=%{x:.3f}<br>Residual=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["danger"])
    fig.update_layout(
        title=dict(
            text=f"Residuals vs fitted — {fit.get('target', '')}",
            x=0.5,
            font=dict(size=18, **PLOTLY_FONT),
        ),
        xaxis_title="Fitted values",
        yaxis_title="Residuals",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=400,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig
