"""
Subplot Plotting Functions
===========================
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, PLOTLY_FONT
from src.utils.seasons import season_hover_html

from .constants import INTERVAL_DISPLAY_NAMES, RAINFALL_COLUMN, SUBPLOT_COLORS
from .data_processing import MAX_PLOT_POINTS, decimate_frame


def create_trace_enhanced(x, y, name, color, interval_label, *, value_label="Level", value_unit="m"):
    """Create a plotly trace with seasonal hover information."""
    customdata = season_hover_html(x)
    scatter_cls = go.Scattergl if len(x) > 1500 else go.Scatter
    mode = "lines"
    return scatter_cls(
        x=x,
        y=y,
        mode=mode,
        name=name,
        line=dict(color=color, width=1.5, shape="linear"),
        marker=dict(
            size=5,
            color=color,
            symbol="circle",
            line=dict(width=1, color="white"),
            opacity=0.8,
        ),
        hovertemplate=(
            f"<b>{name}</b><br>"
            "<b>Date: %{x}</b><br>"
            f"<b>{value_label}: %{{y:.2f}} {value_unit}</b><br>"
            "<b>Season: %{customdata}</b><br>"
            f"<b>Interval: {interval_label}</b><br>"
            "<extra></extra>"
        ),
        customdata=customdata,
        connectgaps=False,
        opacity=0.9,
        hoverlabel=dict(bgcolor="white", bordercolor=color, font=dict(size=10, color="black")),
    )


def _empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16, color=COLORS["text_hint"], family=FONT_FAMILY)),
        plot_bgcolor=COLORS["background"],
        paper_bgcolor=COLORS["light"],
        font=PLOTLY_FONT,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            {
                "text": message,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": dict(size=14, color=COLORS["text_hint"]),
            }
        ],
    )
    return fig


def create_plot_figure(selected_well, resampled_data, interval, plot_index):
    if not selected_well:
        return _empty_figure(
            f"Plot {plot_index + 1} - Select a series",
            "Please select a well (or rainfall) from the dropdown above",
        )

    if isinstance(resampled_data, pd.DataFrame):
        plot_data = resampled_data
    elif isinstance(resampled_data, (dict, list)):
        plot_data = pd.DataFrame(resampled_data)
    else:
        plot_data = pd.DataFrame()

    if plot_data.empty or "DateTime" not in plot_data.columns or selected_well not in plot_data.columns:
        return _empty_figure(
            f"{selected_well} - No Data Available",
            "No data available for selected series and interval",
        )

    well_data = plot_data[["DateTime", selected_well]].dropna()
    # Only thin aggregated intervals; original must stay full resolution.
    if (interval or "original") != "original":
        well_data = decimate_frame(well_data, MAX_PLOT_POINTS)
    if well_data.empty:
        return _empty_figure(
            f"{selected_well} - No Data Available",
            "No data available for selected series and interval",
        )

    x_data = pd.to_datetime(well_data["DateTime"]).to_numpy()
    y_data = pd.to_numeric(well_data[selected_well], errors="coerce").to_numpy(dtype=float)
    interval_key = interval or "original"
    label = INTERVAL_DISPLAY_NAMES.get(interval_key, interval_key)
    color = SUBPLOT_COLORS[plot_index % len(SUBPLOT_COLORS)]

    is_rain = selected_well == RAINFALL_COLUMN
    value_label = "Rainfall" if is_rain else "Level"
    value_unit = "mm" if is_rain else "m"
    y_title = "Rainfall (mm)" if is_rain else "Groundwater Level (m)"
    title_name = "Rainfall (mm_Rain)" if is_rain else selected_well

    fig = go.Figure()
    fig.add_trace(
        create_trace_enhanced(
            x_data,
            y_data,
            title_name,
            color,
            label,
            value_label=value_label,
            value_unit=value_unit,
        )
    )
    fig.update_layout(
        title=dict(
            text=f"<b>{title_name}</b> ({label})",
            x=0.5,
            font=dict(size=16, **PLOTLY_FONT),
        ),
        plot_bgcolor=COLORS["background"],
        paper_bgcolor=COLORS["light"],
        font=PLOTLY_FONT,
        margin=dict(l=60, r=20, t=60, b=60),
        showlegend=False,
        hovermode="closest",
        xaxis=dict(
            type="date",
            showgrid=True,
            gridcolor="rgba(52, 73, 94, 0.15)",
            gridwidth=0.8,
            tickfont=dict(size=12, **PLOTLY_FONT),
            zeroline=False,
            showline=True,
            linecolor="#BDC3C7",
            linewidth=1,
            title=dict(
                text="Date" if plot_index == 3 else "",
                font=dict(size=14, **PLOTLY_FONT),
            ),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(52, 73, 94, 0.15)",
            gridwidth=0.8,
            tickfont=dict(size=12, **PLOTLY_FONT),
            zeroline=False,
            showline=True,
            linecolor="#BDC3C7",
            linewidth=1,
            title=dict(text=y_title, font=dict(size=14, **PLOTLY_FONT)),
        ),
    )
    return fig
