"""
Static Plots Plotting Functions
================================

Functions for creating interactive static plots.
"""

from __future__ import annotations

import traceback
from typing import List, Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, PLOTLY_FONT
from src.utils.seasons import season_hover_html

from .cache import cache_well_data, get_cached_well_data
from .constants import (
    INTERVAL_COLORS,
    INTERVAL_DISPLAY_NAMES,
    PLOT_HEIGHT,
    PLOT_WIDTH,
)
from .data_processing import (
    calculate_all_intervals_for_series,
    preprocess_data_for_speed,
    series_plot_specs,
)


def create_trace(
    x,
    y,
    name,
    color,
    *,
    value_label: str = "Level",
    value_unit: str = "m",
    visible: bool = True,
    show_legend: bool = True,
    mode: str = "markers",
):
    """Create a Plotly trace; uses WebGL for large point counts."""
    customdata = season_hover_html(x)
    scatter_cls = go.Scattergl if len(x) > 1500 else go.Scatter
    return scatter_cls(
        x=x,
        y=y,
        name=name,
        visible=visible,
        showlegend=show_legend,
        mode=mode,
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
            "<extra></extra>"
        ),
        customdata=customdata,
        connectgaps=False,
        opacity=0.9,
        hoverlabel=dict(bgcolor="white", bordercolor=color, font=dict(size=10, color="black")),
    )


def _apply_hydrograph_layout(fig: go.Figure, *, y_title: str = "Value") -> go.Figure:
    """Shared dual-panel layout (original on top, resampled below)."""
    fig.update_layout(
        title=dict(
            text="<b>Interactive Hydrograph</b>",
            font=dict(size=24, **PLOTLY_FONT),
            x=0.5,
            y=0.98,
            xanchor="center",
            yanchor="top",
        ),
        height=PLOT_HEIGHT,
        width=PLOT_WIDTH,
        hovermode="closest",
        showlegend=True,
        paper_bgcolor=COLORS["light"],
        plot_bgcolor=COLORS["background"],
        legend=dict(
            title=dict(text="Time Intervals", font=dict(size=14, **PLOTLY_FONT)),
            bgcolor="rgba(255, 255, 255, 0.95)",
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(size=11, color=COLORS["text_muted"], family=FONT_FAMILY),
            itemsizing="constant",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            traceorder="normal",
            groupclick="toggleitem",
        ),
        margin=dict(t=120, b=80, l=80, r=80),
        yaxis=dict(domain=[0.55, 1], title=y_title),
        yaxis2=dict(domain=[0.08, 0.47], title=y_title),
        uirevision=True,
        dragmode="zoom",
        font=PLOTLY_FONT,
        xaxis=dict(type="date"),
        xaxis2=dict(type="date"),
    )
    fig.update_xaxes(
        title_text="",
        showgrid=True,
        gridcolor="rgba(52, 73, 94, 0.15)",
        zeroline=False,
        showline=True,
        linecolor="#BDC3C7",
        tickfont=dict(size=12, **PLOTLY_FONT),
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Date",
        title_font=dict(size=14, **PLOTLY_FONT),
        showgrid=True,
        gridcolor="rgba(52, 73, 94, 0.15)",
        zeroline=False,
        showline=True,
        linecolor="#BDC3C7",
        tickfont=dict(size=12, **PLOTLY_FONT),
        row=2,
        col=1,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(52, 73, 94, 0.15)",
        zeroline=False,
        showline=True,
        linecolor="#BDC3C7",
        tickfont=dict(size=12, **PLOTLY_FONT),
        title_font=dict(size=14, **PLOTLY_FONT),
    )
    return fig


def build_dual_panel_figure(spec: dict, intervals: dict) -> go.Figure:
    """
    Original dual-panel hydrograph for one series:
    top = Original, bottom = resampled intervals with the usual colours.
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05)

    if "original" in intervals:
        x, y = intervals["original"]
        fig.add_trace(
            create_trace(
                x,
                y,
                INTERVAL_DISPLAY_NAMES["original"],
                INTERVAL_COLORS["original"],
                value_label=spec["value_label"],
                value_unit=spec["value_unit"],
                visible=True,
                show_legend=True,
                mode="lines",
            ),
            row=1,
            col=1,
        )

    for interval in spec["intervals"]:
        if interval == "original" or interval not in intervals:
            continue
        x, y = intervals[interval]
        display_name = INTERVAL_DISPLAY_NAMES.get(interval, interval)
        mode = (
            "lines+markers"
            if interval in ("monthly", "3-monthly", "6-monthly", "yearly")
            else "lines"
        )
        fig.add_trace(
            create_trace(
                x,
                y,
                display_name,
                INTERVAL_COLORS.get(interval, COLORS["primary"]),
                value_label=spec["value_label"],
                value_unit=spec["value_unit"],
                visible=True,
                show_legend=True,
                mode=mode,
            ),
            row=2,
            col=1,
        )

    return _apply_hydrograph_layout(fig, y_title=spec.get("y_title", "Value"))


def plot_interactive_hydrograph(data, well_columns: List[str]) -> Optional[go.Figure]:
    
    try:
        data = preprocess_data_for_speed(data)
        specs = series_plot_specs(data, well_columns)
        if not specs:
            return None

        data_hash = str(hash(str(data.shape) + str(list(data.columns))))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05)

        traces = []
        series_trace_counts = {}
        series_y_titles = {}

        for spec in specs:
            column = spec["column"]
            cache_key = f"{column}:{spec['how']}"
            cached = get_cached_well_data(data_hash, cache_key)
            if cached is not None:
                intervals = cached
            else:
                intervals = calculate_all_intervals_for_series(
                    data,
                    column,
                    how=spec["how"],
                    interval_names=spec["intervals"],
                )
                if intervals:
                    cache_well_data(data_hash, cache_key, intervals)

            if not intervals:
                continue

            trace_count = 0
            # Top panel: original only
            if "original" in intervals:
                x, y = intervals["original"]
                traces.append(
                    (
                        create_trace(
                            x,
                            y,
                            INTERVAL_DISPLAY_NAMES["original"],
                            INTERVAL_COLORS["original"],
                            value_label=spec["value_label"],
                            value_unit=spec["value_unit"],
                            visible=False,
                            show_legend=True,
                            mode="lines",
                        ),
                        1,
                    )
                )
                trace_count += 1

            # Bottom panel: resampled ladder
            for interval in spec["intervals"]:
                if interval == "original" or interval not in intervals:
                    continue
                x, y = intervals[interval]
                display_name = INTERVAL_DISPLAY_NAMES.get(interval, interval)
                mode = (
                    "lines+markers"
                    if interval in ("monthly", "3-monthly", "6-monthly", "yearly")
                    else "lines"
                )
                traces.append(
                    (
                        create_trace(
                            x,
                            y,
                            display_name,
                            INTERVAL_COLORS.get(interval, COLORS["primary"]),
                            value_label=spec["value_label"],
                            value_unit=spec["value_unit"],
                            visible=False,
                            show_legend=True,
                            mode=mode,
                        ),
                        2,
                    )
                )
                trace_count += 1

            series_trace_counts[column] = trace_count
            series_y_titles[column] = spec["y_title"]

        if not traces:
            return None

        for trace, row in traces:
            fig.add_trace(trace, row=row, col=1)

        buttons = [
            {
                "label": "**Select series**",
                "method": "update",
                "args": [
                    {"visible": [False] * len(traces)},
                    {
                        "yaxis.title.text": "Value",
                        "yaxis2.title.text": "Value",
                    },
                ],
            }
        ]
        trace_idx = 0
        for spec in specs:
            column = spec["column"]
            if column not in series_trace_counts:
                continue
            count = series_trace_counts[column]
            visibility = [False] * len(traces)
            visibility[trace_idx : trace_idx + count] = [True] * count
            y_title = series_y_titles[column]
            buttons.append(
                {
                    "label": spec["label"],
                    "method": "update",
                    "args": [
                        {"visible": visibility},
                        {
                            "yaxis.title.text": y_title,
                            "yaxis2.title.text": y_title,
                        },
                    ],
                }
            )
            trace_idx += count

        dropdown_menu = [
            {
                "buttons": buttons,
                "direction": "down",
                "showactive": True,
                "active": 0,
                "x": 1.00,
                "xanchor": "right",
                "y": 1.15,
                "yanchor": "top",
                "bgcolor": "rgba(255, 255, 255, 0.95)",
                "bordercolor": COLORS["border"],
                "borderwidth": 2,
                "font": dict(size=12, color=COLORS["text_muted"], family=FONT_FAMILY),
            }
        ]

        fig.update_layout(
            title=dict(
                text="<b>Interactive Hydrograph</b>",
                font=dict(size=24, **PLOTLY_FONT),
                x=0.5,
                y=0.98,
                xanchor="center",
                yanchor="top",
            ),
            height=PLOT_HEIGHT,
            width=PLOT_WIDTH,
            updatemenus=dropdown_menu,
            hovermode="closest",
            showlegend=True,
            paper_bgcolor=COLORS["light"],
            plot_bgcolor=COLORS["background"],
            legend=dict(
                title=dict(text="Time Intervals", font=dict(size=14, **PLOTLY_FONT)),
                bgcolor="rgba(255, 255, 255, 0.95)",
                bordercolor=COLORS["border"],
                borderwidth=1,
                font=dict(size=11, color=COLORS["text_muted"], family=FONT_FAMILY),
                itemsizing="constant",
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5,
                traceorder="normal",
                groupclick="toggleitem",
            ),
            margin=dict(t=120, b=80, l=80, r=80),
            yaxis=dict(domain=[0.55, 1], title="Value"),
            yaxis2=dict(domain=[0.08, 0.47], title="Value"),
            uirevision=True,
            dragmode="zoom",
            font=PLOTLY_FONT,
            xaxis=dict(type="date"),
            xaxis2=dict(type="date"),
        )

        fig.update_xaxes(
            title_text="",
            showgrid=True,
            gridcolor="rgba(52, 73, 94, 0.15)",
            zeroline=False,
            showline=True,
            linecolor="#BDC3C7",
            tickfont=dict(size=12, **PLOTLY_FONT),
            row=1,
            col=1,
        )
        fig.update_xaxes(
            title_text="Date",
            title_font=dict(size=14, **PLOTLY_FONT),
            showgrid=True,
            gridcolor="rgba(52, 73, 94, 0.15)",
            zeroline=False,
            showline=True,
            linecolor="#BDC3C7",
            tickfont=dict(size=12, **PLOTLY_FONT),
            row=2,
            col=1,
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(52, 73, 94, 0.15)",
            zeroline=False,
            showline=True,
            linecolor="#BDC3C7",
            tickfont=dict(size=12, **PLOTLY_FONT),
            title_font=dict(size=14, **PLOTLY_FONT),
        )

        return fig
    except Exception:
        traceback.print_exc()
        return None
