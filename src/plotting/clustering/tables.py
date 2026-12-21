"""Result tables for Groundwater Clustering."""

from __future__ import annotations

from typing import Dict

import pandas as pd
from dash import dash_table, html

from .constants import SEASON_COLORS
from .styles import COLORS, FONT_FAMILY


def _format_value(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if isinstance(val, float):
        return f"{val:.3f}" if abs(val) < 1000 else f"{val:.1f}"
    return val


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for col in work.columns:
        if pd.api.types.is_float_dtype(work[col]):
            work[col] = work[col].map(_format_value)
        else:
            work[col] = work[col].where(pd.notnull(work[col]), "—")
    return work


def _season_styles(work: pd.DataFrame):
    rules = []
    season_cols = [
        c
        for c in work.columns
        if str(c).lower() in {"season", "dominant season", "peak month"}
        or str(c) in SEASON_COLORS
    ]
    for col in work.columns:
        if str(col) not in {"Season", "Dominant season"}:
            continue
        for season, color in SEASON_COLORS.items():
            query = (
                f'{{{col}}} = "{season}"'
                if str(col) == "Season"
                else f'{{{col}}} contains "{season}"'
            )
            rules.append(
                {
                    "if": {"filter_query": query, "column_id": col},
                    "backgroundColor": color,
                    "color": "white",
                    "fontWeight": "bold",
                }
            )
    return rules


def _one_table(title: str, df: pd.DataFrame):
    work = _prepare(df)
    page = len(work) > 25
    return html.Div(
        [
            html.H4(
                title,
                style={
                    "color": COLORS["text"],
                    "fontFamily": FONT_FAMILY,
                    "marginBottom": "8px",
                    "marginTop": "8px",
                },
            ),
            dash_table.DataTable(
                columns=[{"name": c, "id": c} for c in work.columns],
                data=work.to_dict("records"),
                fill_width=False,
                filter_action="native" if page else "none",
                sort_action="native",
                page_action="native" if page else "none",
                page_size=25,
                style_table={"overflowX": "auto", "minWidth": "100%"},
                style_header={
                    "backgroundColor": COLORS["primary"],
                    "color": "white",
                    "fontWeight": "bold",
                    "fontFamily": FONT_FAMILY,
                    "fontSize": "12px",
                    "whiteSpace": "normal",
                    "padding": "10px 12px",
                    "border": f"1px solid {COLORS['primary_dark']}",
                },
                style_cell={
                    "textAlign": "left",
                    "padding": "9px 12px",
                    "fontFamily": FONT_FAMILY,
                    "fontSize": "13px",
                    "color": COLORS["text"],
                    "border": f"1px solid {COLORS['border']}",
                    "whiteSpace": "nowrap",
                    "minWidth": "90px",
                },
                style_data_conditional=_season_styles(work),
            ),
        ],
        style={
            "width": "100%",
            "overflowX": "auto",
            "marginBottom": "18px",
        },
    )


def render_result_tables(tables: Dict[str, pd.DataFrame]):
    if not tables:
        return html.Div()
    return html.Div([_one_table(title, df) for title, df in tables.items()])
