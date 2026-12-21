"""Plotly figures for Groundwater Clustering."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils.seasons import season_labels

from .constants import CLUSTER_COLORS, MONTH_NAMES, MONTH_SEASONS, SEASON_COLORS
from .styles import COLORS, PLOTLY_FONT


def _title(text: str) -> dict:
    """Keep the chart title above the horizontal legend."""
    return dict(
        text=text,
        x=0.5,
        y=0.98,
        yanchor="top",
        pad=dict(t=4, b=16),
        font=dict(size=18, **PLOTLY_FONT),
    )


def _legend() -> dict:
    """Horizontal legend just above the plot, below the title."""
    return dict(
        title=dict(text="Legend", font=dict(size=12, **PLOTLY_FONT)),
        orientation="h",
        yanchor="bottom",
        y=1.02,
        x=0,
        xanchor="left",
        bgcolor="rgba(255,255,255,0.95)",
        bordercolor=COLORS["border"],
        borderwidth=1,
        font=dict(size=12, **PLOTLY_FONT),
        itemclick="toggle",
        itemdoubleclick="toggleothers",
        tracegroupgap=10,
    )


def _hex_rgb(value: str) -> tuple[int, int, int]:
    text = (value or COLORS["primary"]).lstrip("#")
    if len(text) != 6:
        text = COLORS["primary"].lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _mix_rgb(start: tuple[int, int, int], end: tuple[int, int, int], amount: float) -> str:
    mixed = tuple(int(round(a + (b - a) * amount)) for a, b in zip(start, end))
    return "#{:02x}{:02x}{:02x}".format(*mixed)


def _cluster_colorscale(colour: str) -> list:
    """Pale-to-cluster colour scale so each cluster heatmap keeps its own hue."""
    base = _hex_rgb(colour)
    white = (255, 255, 255)
    return [
        [0.0, _mix_rgb(white, base, 0.10)],
        [0.5, _mix_rgb(white, base, 0.55)],
        [1.0, _mix_rgb(white, base, 1.0)],
    ]


def _season_hover(name: str) -> str:
    return f'<span style="color:{SEASON_COLORS[name]}">{name}</span>'


def _hoverlabel() -> dict:
    """Light hover so season colours stay readable."""
    return dict(
        bgcolor="white",
        bordercolor=COLORS["border"],
        font=dict(size=13, family=PLOTLY_FONT["family"], color=PLOTLY_FONT["color"]),
    )


def _season_for_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Summer"
    if month in (3, 4, 5):
        return "Autumn"
    if month in (6, 7, 8):
        return "Winter"
    return "Spring"


def _add_season_backgrounds(fig, x_index, opacity: float = 0.16):
    """Light NZ-season strips using the clustering season colours."""
    if x_index is None or len(x_index) == 0:
        return fig
    idx = pd.DatetimeIndex(pd.to_datetime(list(x_index)))
    if len(idx) == 0:
        return fig
    months = idx.to_period("M").unique()
    for period in months:
        start = max(period.to_timestamp(how="start"), idx.min())
        end = min(period.to_timestamp(how="end"), idx.max())
        if start > end:
            continue
        season = _season_for_month(int(start.month))
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor=SEASON_COLORS[season],
            opacity=opacity,
            line_width=0,
            layer="below",
            annotation_text="",
        )
    return fig


def _add_season_legend(fig) -> None:
    for season, color in SEASON_COLORS.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, color=color),
                name=season,
                hoverinfo="skip",
            )
        )


def _colour_month_ticks(fig, row: Optional[int] = None, col: Optional[int] = None) -> None:
    """Colour month names with the NZ season colour."""
    axis = {}
    if row is not None:
        axis = dict(row=row, col=col or 1)
    fig.update_xaxes(showticklabels=False, **axis)
    yref = "paper" if row is None else f"y{row if row > 1 else ''} domain"
    xref = "x" if row is None else f"x{row if row > 1 else ''}"
    for month in MONTH_NAMES:
        season = MONTH_SEASONS[month]
        fig.add_annotation(
            x=month,
            xref=xref,
            y=0,
            yref=yref,
            yshift=-22,
            text=month,
            showarrow=False,
            font=dict(size=13, family=PLOTLY_FONT["family"], color=SEASON_COLORS[season]),
        )


def empty_figure(message: str = "Run clustering to see results.") -> go.Figure:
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


def pca_figure(labelled: pd.DataFrame, explained=(0.0, 0.0)) -> go.Figure:
    fig = go.Figure()
    for name, grp in labelled.groupby("Cluster name", sort=False):
        color = grp["Colour"].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=grp["PC1"],
                y=grp["PC2"],
                mode="markers",
                name=str(name),
                marker=dict(size=9, color=color, line=dict(width=0.4, color="white")),
                text=grp["Item"],
                hovertemplate="%{text}<br>PC1 %{x:.2f}<br>PC2 %{y:.2f}<extra>"
                + str(name)
                + "</extra>",
            )
        )
    e1, e2 = explained
    fig.update_layout(
        title=_title("Cluster map (PCA)"),
        xaxis_title=f"PC1 ({100 * e1:.1f}% variance)",
        yaxis_title=f"PC2 ({100 * e2:.1f}% variance)",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=480,
        legend=_legend(),
        margin=dict(l=60, r=30, t=112, b=58),
    )
    return fig


def year_month_figure(
    result: dict,
    display_well: Optional[str] = None,
) -> go.Figure:
    """Year × month mean levels for one well, so months stay tied to a calendar year."""
    frame = result["frame"]
    wells = result["wells"]
    well = display_well if display_well in frame.columns else (wells[0] if wells else None)
    if not well or well not in frame.columns:
        return empty_figure("Select a well to show the year–month map.")

    series = frame[well].dropna()
    if series.empty:
        return empty_figure("No level data for this well.")

    labelled = result.get("labelled")
    cluster_by_year = {}
    if (
        isinstance(labelled, pd.DataFrame)
        and not labelled.empty
        and "Year" in labelled.columns
        and "Well" in labelled.columns
        and "Cluster name" in labelled.columns
    ):
        for _, row in labelled.iterrows():
            if row.get("Well") != well or pd.isna(row.get("Year")):
                continue
            year = int(row["Year"])
            # One cluster per year when the item is a year or site–year.
            if year not in cluster_by_year:
                cluster_by_year[year] = str(row["Cluster name"])

    monthly = series.groupby([series.index.year, series.index.month]).mean()
    years = [int(y) for y in sorted(series.index.year.unique())]
    z = []
    custom = []
    for year in years:
        z_row = []
        c_row = []
        cluster = cluster_by_year.get(year, "—")
        for month in range(1, 13):
            value = monthly.get((year, month), np.nan)
            z_row.append(None if pd.isna(value) else float(value))
            season = _season_for_month(month)
            c_row.append([_season_hover(season), cluster])
        z.append(z_row)
        custom.append(c_row)

    hover = (
        "Year %{y}<br>%{x}<br>Level %{z:.3f} m<br>Season %{customdata[0]}"
        + ("<br>%{customdata[1]}" if cluster_by_year else "")
        + "<extra></extra>"
    )
    fig = go.Figure(
        go.Heatmap(
            x=MONTH_NAMES,
            y=years,
            z=z,
            customdata=custom,
            colorscale=[
                [0.0, "#f4fbfb"],
                [0.5, "#5dade2"],
                [1.0, "#0e4d6c"],
            ],
            colorbar=dict(title="Level (m)"),
            hovertemplate=hover,
            hoverongaps=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        title=_title(f"Year and month levels — {well}"),
        yaxis_title="Year",
        xaxis=dict(tickfont=dict(size=13)),
        yaxis=dict(autorange="reversed", dtick=1, tickfont=dict(size=13)),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=max(560, 130 + 62 * len(years)),
        legend=_legend(),
        margin=dict(l=70, r=40, t=118, b=78),
        showlegend=True,
        hoverlabel=_hoverlabel(),
    )
    _add_season_legend(fig)
    _colour_month_ticks(fig)
    return fig


def _cluster_level_series(result: dict, grp: pd.DataFrame) -> pd.Series:
    """Level series for one cluster, used by the year–month cluster heatmaps."""
    frame = result["frame"]
    mode = result["mode"]
    if mode == "sites" and "Well" in grp.columns:
        wells = [w for w in grp["Well"] if w in frame.columns]
        if not wells:
            return pd.Series(dtype=float)
        return frame[wells].mean(axis=1).dropna()

    if mode in {"years", "site_years"} and {"Well", "Year"}.issubset(grp.columns):
        pieces = []
        for _, row in grp.iterrows():
            well = row["Well"]
            if well not in frame.columns or pd.isna(row.get("Year")):
                continue
            series = frame[well].dropna()
            pieces.append(series[series.index.year == int(row["Year"])])
        if not pieces:
            return pd.Series(dtype=float)
        return pd.concat(pieces).sort_index()

    if mode == "season_years" and {"Well", "Year", "Season"}.issubset(grp.columns):
        pieces = []
        for _, row in grp.iterrows():
            well = row["Well"]
            if well not in frame.columns or pd.isna(row.get("Year")) or pd.isna(row.get("Season")):
                continue
            series = frame[well].dropna()
            if series.empty:
                continue
            labels = np.asarray(season_labels(series.index))
            season_years = []
            for ts, season in zip(series.index, labels):
                season_year = int(ts.year)
                if ts.month == 12 and season == "Summer":
                    season_year += 1
                season_years.append(season_year)
            mask = (labels == str(row["Season"])) & (
                np.asarray(season_years) == int(row["Year"])
            )
            piece = series[mask]
            if not piece.empty:
                pieces.append(piece)
        if not pieces:
            return pd.Series(dtype=float)
        return pd.concat(pieces).sort_index()

    if {"Year", "Month", "Mean level (m)"}.issubset(grp.columns):
        month_map = {name: i + 1 for i, name in enumerate(MONTH_NAMES)}
        stamps = []
        values = []
        for _, row in grp.iterrows():
            month = month_map.get(row.get("Month"))
            if month is None or pd.isna(row.get("Year")):
                continue
            stamps.append(pd.Timestamp(year=int(row["Year"]), month=int(month), day=15))
            values.append(float(row["Mean level (m)"]))
        if not stamps:
            return pd.Series(dtype=float)
        return pd.Series(values, index=pd.DatetimeIndex(stamps)).groupby(level=0).mean()

    return pd.Series(dtype=float)


def cluster_heatmap_figure(result: dict) -> go.Figure:
    """Year × month mean level for each cluster."""
    labelled = result.get("labelled")
    if labelled is None or labelled.empty:
        return empty_figure("Cluster heatmaps appear after clustering.")

    groups = list(labelled.groupby("Cluster name", sort=False))
    panels = []
    for name, grp in groups:
        series = _cluster_level_series(result, grp)
        if series.empty:
            continue
        monthly = series.groupby([series.index.year, series.index.month]).mean()
        years = [int(y) for y in sorted(series.index.year.unique())]
        z = []
        custom = []
        for year in years:
            z_row = []
            c_row = []
            for month in range(1, 13):
                value = monthly.get((year, month), np.nan)
                z_row.append(None if pd.isna(value) else float(value))
                season = _season_for_month(month)
                c_row.append(_season_hover(season))
            z.append(z_row)
            custom.append(c_row)
        colour = (
            str(grp["Colour"].iloc[0])
            if "Colour" in grp.columns and pd.notna(grp["Colour"].iloc[0])
            else CLUSTER_COLORS[len(panels) % len(CLUSTER_COLORS)]
        )
        panels.append((str(name), years, z, custom, colour))

    if not panels:
        return empty_figure("Cluster heatmaps appear after clustering.")

    n = len(panels)
    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[name for name, _years, _z, _custom, _colour in panels],
        vertical_spacing=0.07 if n < 4 else 0.045,
    )
    for i, (name, years, z, custom, colour) in enumerate(panels, start=1):
        cells = [cell for row in z for cell in row if cell is not None]
        zmin = float(min(cells)) if cells else None
        zmax = float(max(cells)) if cells else None
        fig.add_trace(
            go.Heatmap(
                x=MONTH_NAMES,
                y=years,
                z=z,
                customdata=custom,
                colorscale=_cluster_colorscale(colour),
                zmin=zmin,
                zmax=zmax,
                showscale=True,
                colorbar=dict(
                    title="Level (m)",
                    thickness=14,
                    len=(0.74 / n),
                    y=(n - i + 0.5) / n,
                    yanchor="middle",
                ),
                hovertemplate=(
                    f"{name}<br>Year %{{y}}<br>%{{x}}<br>"
                    "Level %{z:.3f} m<br>Season %{customdata}<extra></extra>"
                ),
                hoverongaps=False,
                xgap=2,
                ygap=2,
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(
            autorange="reversed",
            dtick=1,
            title_text="Year",
            tickfont=dict(size=13),
            row=i,
            col=1,
        )
        fig.update_xaxes(tickfont=dict(size=13), row=i, col=1)
        if i < n:
            fig.update_xaxes(showticklabels=False, row=i, col=1)
    _colour_month_ticks(fig, row=n, col=1)
    for annotation, (_name, _years, _z, _custom, colour) in zip(
        fig.layout.annotations, panels
    ):
        annotation.font = {**PLOTLY_FONT, "size": 16, "color": colour}
    legend = _legend()
    legend["y"] = 1.035
    fig.update_layout(
        title=_title("Cluster year and month levels"),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=max(580, 150 + 340 * n),
        legend=legend,
        margin=dict(l=70, r=80, t=142, b=78),
        showlegend=True,
        hoverlabel=_hoverlabel(),
    )
    _add_season_legend(fig)
    return fig


def cluster_year_figure(cluster_years: pd.DataFrame) -> go.Figure:
    """Mean level of each cluster in each calendar year."""
    if cluster_years is None or cluster_years.empty:
        return empty_figure("Cluster years appear after clustering.")

    fig = go.Figure()
    for name, grp in cluster_years.groupby("Cluster", sort=False):
        colour = grp["Colour"].iloc[0] if "Colour" in grp.columns else COLORS["primary"]
        ordered = grp.sort_values("Year")
        fig.add_trace(
            go.Bar(
                x=ordered["Year"].astype(int),
                y=ordered["Mean level (m)"],
                name=str(name),
                marker_color=colour,
                hovertemplate=(
                    "%{fullData.name}<br>Year %{x}<br>"
                    "Mean level %{y:.3f} m<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="group",
        title=_title("Cluster level by year"),
        xaxis_title="Year",
        yaxis_title="Mean groundwater level (m)",
        xaxis=dict(dtick=1),
        template="plotly_white",
        font=PLOTLY_FONT,
        height=440,
        legend=_legend(),
        margin=dict(l=60, r=30, t=112, b=58),
    )
    return fig


def hydrograph_figure(
    result: dict,
    display_well: Optional[str] = None,
) -> go.Figure:
    """Resampled groundwater level series for one well, with NZ season hover."""
    frame = result["frame"]
    wells = result["wells"]
    well = display_well if display_well in frame.columns else (wells[0] if wells else None)
    if not well or well not in frame.columns:
        return empty_figure("Select a well to show the groundwater level plot.")

    series = frame[well].dropna()
    if series.empty:
        return empty_figure("No level data for this well.")

    fig = go.Figure()
    _add_season_backgrounds(fig, series.index, opacity=0.16)

    seasons = season_labels(pd.DatetimeIndex(series.index))
    season_hover = [_season_hover(name) for name in seasons]
    fig.add_trace(
        go.Scattergl(
            x=series.index,
            y=series.to_numpy(dtype=float),
            mode="lines",
            name=well,
            line=dict(color=COLORS["primary"], width=1.8),
            customdata=season_hover,
            hovertemplate=(
                "Level %{y:.3f} m<br>"
                "Season %{customdata}<extra></extra>"
            ),
        )
    )

    _add_season_legend(fig)

    fig.update_layout(
        title=_title(f"Groundwater level — {well}"),
        xaxis_title="Date",
        xaxis_hoverformat="%B %d, %Y",
        yaxis_title="Groundwater level (m)",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=500,
        legend=_legend(),
        margin=dict(l=60, r=30, t=112, b=58),
        hovermode="x unified",
        hoverlabel=_hoverlabel(),
    )
    return fig


def k_search_figure(k_search: pd.DataFrame) -> go.Figure:
    if k_search is None or k_search.empty:
        return empty_figure("Auto k was not used.")
    fig = go.Figure(
        go.Scatter(
            x=k_search["k"],
            y=k_search["Silhouette"],
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2),
            marker=dict(size=8),
            name="Silhouette",
        )
    )
    fig.update_layout(
        title=_title("Silhouette by k"),
        xaxis_title="k",
        yaxis_title="Silhouette",
        template="plotly_white",
        font=PLOTLY_FONT,
        height=360,
        legend=_legend(),
        margin=dict(l=60, r=30, t=112, b=58),
    )
    return fig
