"""Interactive Dash DataTables for Mann-Kendall results (professional display)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
from dash import dash_table, dcc, html

from src.utils.seasons import SEASON_COLORS

from .styles import COLORS, FONT_FAMILY

_SEASON_NAMES = ("Summer", "Autumn", "Winter", "Spring")

# Hide internal / noisy columns from the UI
_DROP_COLUMNS = {
    "analysis_type",
    "error message",
    "overall_max_description",
    "overall_min_description",
    "max_season_count",
    "min_season_count",
    "smoothing_applied",
}

# Canonical display labels (case-insensitive match on source column id)
_COLUMN_LABELS = {
    "well": "Well",
    "trend": "Trend",
    "p-value": "P-value",
    "p_value": "P-value",
    "tau": "Tau",
    "z-score": "Z-score",
    "z_score": "Z-score",
    "slope (m/day)": "Slope (m/day)",
    "slope (mm/year)": "Slope (mm/year)",
    "sen slope (m/day)": "Sen slope (m/day)",
    "slope": "Slope (m/day)",
    "direction": "Direction",
    "method": "Method",
    "zeros excluded": "Zeros excluded",
    "intercept": "Intercept",
    "interpretation": "Interpretation",
    "n points": "N",
    "n_points": "N",
    "original n points": "Original N",
    "original_n_points": "Original N",
    "rolling window": "Rolling window (days)",
    "rolling_window": "Rolling window (days)",
    "rolling_window_size": "Rolling window (days)",
    "mean level (m)": "Mean level (m)",
    "mean_level": "Mean level (m)",
    "mean_level_m": "Mean level (m)",
    "min level (m)": "Min level (m)",
    "min_level": "Min level (m)",
    "minimum_level_m": "Min level (m)",
    "max level (m)": "Max level (m)",
    "max_level": "Max level (m)",
    "maximum_level_m": "Max level (m)",
    "std level (m)": "Std level (m)",
    "std_level": "Std level (m)",
    "std_dev_m": "Std level (m)",
    "median_level_m": "Median level (m)",
    "start date": "Start date",
    "end date": "End date",
    "period": "Period",
    "year": "Year",
    "year1": "Year 1",
    "year2": "Year 2",
    "year1_tau": "Year 1 tau",
    "year2_tau": "Year 2 tau",
    "year1_p_value": "Year 1 p-value",
    "year2_p_value": "Year 2 p-value",
    "year1_trend": "Year 1 trend",
    "year2_trend": "Year 2 trend",
    "s": "S",
    "var_s": "Var S",
    "mean": "Mean level (m)",
    "season": "Season",
    "min_season": "Min season",
    "max_season": "Max season",
    "min_date": "Min date",
    "max_date": "Max date",
    "hydrological_year": "Hydrological year",
    "data_points": "N",
    "malf_m": "MALF (m)",
    "malf_std_dev_m": "MALF std (m)",
    "overall_max_level_m": "Overall max (m)",
    "overall_max_season": "Overall max season",
    "overall_max_date": "Overall max date",
    "overall_min_level_m": "Overall min (m)",
    "overall_min_season": "Overall min season",
    "overall_min_date": "Overall min date",
    "block": "Block",
    "slope (mm/year)": "Slope (mm/year)",
    "duration (days)": "Duration (days)",
    "total declining (days)": "Declining (days)",
    "total rising (days)": "Rising (days)",
    "declining periods": "Declining periods",
    "rising periods": "Rising periods",
    "10th percentile": "10th percentile (m)",
    "5th percentile": "5th percentile (m)",
    "days below 10th / year": "Days below 10th / year",
    "days below 5th / year": "Days below 5th / year",
    "total days declining per year": "Declining days / year",
    "total days rising per year": "Rising days / year",
    "maximum declining duration": "Max declining duration",
    "minimum declining duration": "Min declining duration",
    "maximum rising duration": "Max rising duration",
    "minimum rising duration": "Min rising duration",
    "years analysed": "Years analysed",
    "adaptive threshold": "Adaptive threshold",
    "threshold": "Threshold",
    "error": "Error",
}

_SEASON_COL_KEYS = {
    "season",
    "period",
    "min season",
    "max season",
    "min_season",
    "max_season",
    "overall max season",
    "overall min season",
    "overall_max_season",
    "overall_min_season",
}

_TREND_COL_KEYS = {
    "trend",
    "interpretation",
    "direction",
    "year 1 trend",
    "year 2 trend",
    "year1_trend",
    "year2_trend",
}

_PVALUE_COL_KEYS = {
    "p-value",
    "p_value",
    "year 1 p-value",
    "year 2 p-value",
    "year1_p_value",
    "year2_p_value",
}


def _label_for(col: str) -> str:
    key = str(col).strip()
    mapped = _COLUMN_LABELS.get(key.lower())
    if mapped:
        return mapped
    # Title-case leftover snake_case
    if "_" in key:
        return key.replace("_", " ").strip().title()
    return key


def _prepare_display(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Drop noisy columns, rename for display, put Well first.
    Returns (display_df, {display_name: source_id_used_in_data}).
    """
    work = df.copy()
    keep = []
    for col in work.columns:
        if str(col).strip().lower() in _DROP_COLUMNS:
            continue
        # Hide Error Message when every value is None/None-like
        if str(col).strip().lower() in {"error message", "error_message"}:
            vals = work[col].astype(str).str.strip().str.lower()
            if vals.isin({"none", "nan", "", "n/a"}).all():
                continue
        keep.append(col)
    work = work[keep]

    rename = {col: _label_for(col) for col in work.columns}
    # Ensure unique display names
    seen: Dict[str, int] = {}
    unique_rename = {}
    for src, label in rename.items():
        if label in seen:
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        else:
            seen[label] = 1
        unique_rename[src] = label
    work = work.rename(columns=unique_rename)

    if "Well" in work.columns:
        cols = ["Well"] + [c for c in work.columns if c != "Well"]
        work = work[cols]

    return work, {v: k for k, v in unique_rename.items()}


def _safe_records(df: pd.DataFrame) -> List[dict]:
    """JSON-safe records for DataTable (NaN → None, timestamps → str)."""
    clean = df.copy()
    for col in clean.columns:
        if pd.api.types.is_datetime64_any_dtype(clean[col]):
            clean[col] = clean[col].dt.strftime("%Y-%m-%d")
        elif clean[col].dtype == object:
            clean[col] = clean[col].map(
                lambda v: (
                    v.strftime("%Y-%m-%d")
                    if isinstance(v, pd.Timestamp)
                    else (None if (isinstance(v, float) and pd.isna(v)) or pd.isna(v) else v)
                )
            )
        elif pd.api.types.is_numeric_dtype(clean[col]):
            clean[col] = clean[col].round(6)
    return clean.where(pd.notnull(clean), None).to_dict("records")


def _column_defs(df: pd.DataFrame) -> List[dict]:
    cols = []
    for name in df.columns:
        col_id = str(name)
        col = {"name": col_id, "id": col_id, "selectable": False}
        series = df[name]
        if pd.api.types.is_numeric_dtype(series):
            col["type"] = "numeric"
            if "p-value" in col_id.lower() or col_id.lower() == "tau":
                col["format"] = {"specifier": ".4g"}
            else:
                col["format"] = {"specifier": ".4~g"}
        else:
            col["type"] = "text"
        cols.append(col)
    return cols


def _column_width_rules(df: pd.DataFrame) -> List[dict]:
    """Per-column widths so long text is readable when scrolling horizontally."""
    rules = []
    for col in df.columns:
        key = str(col).lower()
        if key in {"interpretation", "error", "error message", "analysis method"}:
            width = {"minWidth": "260px", "width": "320px", "maxWidth": "420px", "whiteSpace": "normal"}
        elif key in {"well", "period", "block", "start date", "end date"}:
            width = {"minWidth": "110px", "width": "130px", "maxWidth": "180px"}
        elif key in {"n", "s", "var s", "year", "year 1", "year 2"}:
            width = {"minWidth": "70px", "width": "80px", "maxWidth": "100px"}
        else:
            width = {"minWidth": "100px", "width": "120px", "maxWidth": "180px"}
        rules.append({"if": {"column_id": str(col)}, **width})
    return rules


def _season_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        key = str(col).lower()
        if key not in _SEASON_COL_KEYS and "season" not in key and key != "period":
            continue
        sample = df[col].dropna().astype(str).head(40)
        if sample.empty:
            continue
        if any(any(s in val for s in _SEASON_NAMES) for val in sample):
            return str(col)
    return None


def _style_conditional(df: pd.DataFrame) -> List[dict]:
    rules: List[dict] = [
        {"if": {"row_index": "odd"}, "backgroundColor": COLORS["light"]},
    ]

    for col in df.columns:
        col_l = str(col).lower()
        if col_l in _TREND_COL_KEYS or "trend" in col_l:
            for needle, color in (
                ("increasing", COLORS["success"]),
                ("decreasing", COLORS["danger"]),
                ("no trend", COLORS["text_hint"]),
                ("no_trend", COLORS["text_hint"]),
            ):
                rules.append(
                    {
                        "if": {
                            "filter_query": f'{{{col}}} contains "{needle}"',
                            "column_id": str(col),
                        },
                        "color": color,
                        "fontWeight": "bold",
                    }
                )
        if col_l in _PVALUE_COL_KEYS or col_l == "p-value":
            rules.append(
                {
                    "if": {
                        "filter_query": f"{{{col}}} < 0.05",
                        "column_id": str(col),
                    },
                    "color": COLORS["success"],
                    "fontWeight": "bold",
                }
            )

    season_col = _season_column(df)
    if season_col:
        for season, color in SEASON_COLORS.items():
            tint = color + "22"
            rules.append(
                {
                    "if": {"filter_query": f'{{{season_col}}} contains "{season}"'},
                    "backgroundColor": tint,
                }
            )
            rules.append(
                {
                    "if": {
                        "filter_query": f'{{{season_col}}} contains "{season}"',
                        "column_id": season_col,
                    },
                    "color": color,
                    "fontWeight": "bold",
                }
            )

    return rules


def _legend() -> html.Div:
    chips = []
    for name, color in SEASON_COLORS.items():
        chips.append(
            html.Span(
                [
                    html.Span(
                        style={
                            "display": "inline-block",
                            "width": "10px",
                            "height": "10px",
                            "borderRadius": "2px",
                            "backgroundColor": color,
                            "marginRight": "6px",
                            "verticalAlign": "middle",
                        }
                    ),
                    name,
                ],
                style={
                    "marginRight": "14px",
                    "color": COLORS["text"],
                    "fontFamily": FONT_FAMILY,
                    "fontSize": "12px",
                },
            )
        )
    return html.Div(
        [html.Span("NZ seasons", style={"fontWeight": "bold", "marginRight": "10px"})]
        + chips,
        style={"marginBottom": "8px", "marginTop": "2px"},
    )


def dataframe_table(
    df: pd.DataFrame,
    title: str,
    *,
    table_id: Optional[str] = None,
    page_size: int = 20,
) -> html.Div:
    """Sortable / filterable DataTable with consistent labels and colour cues."""
    heading = {
        "color": COLORS["text"],
        "fontFamily": FONT_FAMILY,
        "marginTop": "4px",
        "marginBottom": "8px",
        "fontSize": "16px",
        "fontWeight": "bold",
    }

    if df is None or df.empty:
        return html.Div(
            [
                html.H4(title, style=heading),
                html.P(
                    "No results for this table with the current selection.",
                    style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
                ),
            ],
            style={"marginBottom": "16px"},
        )

    work, _ = _prepare_display(df)
    if work.empty:
        return html.Div(
            [
                html.H4(title, style=heading),
                html.P(
                    "No results for this table with the current selection.",
                    style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
                ),
            ],
            style={"marginBottom": "16px"},
        )

    season_col = _season_column(work)
    tid = table_id or f"mk-dt-{abs(hash(title)) % 10_000_000}"

    n_cols = len(work.columns)
    # Force content wider than the card so the horizontal scrollbar can travel.
    table_min_width = max(960, n_cols * 140)

    return html.Div(
        [
            html.H4(title, style=heading),
            _legend() if season_col else html.Div(),
            html.Div(
                dash_table.DataTable(
                    id=tid,
                    columns=_column_defs(work),
                    data=_safe_records(work),
                    sort_action="native",
                    filter_action="none",
                    page_action="native",
                    page_size=page_size,
                    page_current=0,
                    fill_width=False,
                    style_table={
                        "minWidth": f"{table_min_width}px",
                        "width": f"{table_min_width}px",
                        "maxHeight": "560px",
                        "overflowY": "auto",
                        "border": f"1px solid {COLORS['border']}",
                        "borderRadius": "6px",
                    },
                    style_header={
                        "backgroundColor": COLORS["primary"],
                        "fontWeight": "bold",
                        "color": "white",
                        "fontFamily": FONT_FAMILY,
                        "fontSize": "12px",
                        "border": f"1px solid {COLORS['primary_dark']}",
                        "whiteSpace": "normal",
                        "height": "auto",
                        "textAlign": "left",
                        "padding": "10px 12px",
                    },
                    style_cell={
                        "textAlign": "left",
                        "padding": "9px 12px",
                        "fontFamily": FONT_FAMILY,
                        "fontSize": "13px",
                        "color": COLORS["text"],
                        "border": f"1px solid {COLORS['border']}",
                        "backgroundColor": COLORS["background"],
                        "whiteSpace": "nowrap",
                        "height": "auto",
                    },
                    style_cell_conditional=_column_width_rules(work),
                    style_data_conditional=_style_conditional(work),
                    css=[
                        {
                            "selector": ".dash-spreadsheet-menu",
                            "rule": "display: none",
                        },
                    ],
                ),
                style={
                    "width": "100%",
                    "maxWidth": "100%",
                    "overflowX": "scroll",
                    "overflowY": "hidden",
                    "WebkitOverflowScrolling": "touch",
                    "paddingBottom": "6px",
                },
            ),
        ],
        style={
            "marginBottom": "22px",
            "fontFamily": FONT_FAMILY,
            "backgroundColor": COLORS["background"],
            "padding": "4px 0 8px 0",
            "maxWidth": "100%",
        },
    )


_GROUP_LABELS = {
    "original": "Original Mann-Kendall",
    "hamed_rao": "Hamed–Rao Mann-Kendall",
    "yue_wang": "Yue–Wang Mann-Kendall",
    "sen_slope": "Sen’s slope",
    "seasonal": "Seasonal",
    "hydro_year": "Hydrological year",
    "yearly_stats": "Yearly statistics",
    "time_evolution": "Time evolution",
    "duration_low_flow": "Duration & low flow",
}

_TAB_STYLE = {
    "padding": "10px 16px",
    "fontFamily": FONT_FAMILY,
    "fontSize": "13px",
    "color": COLORS["text_muted"],
    "border": f"1px solid {COLORS['border']}",
    "backgroundColor": COLORS["light"],
    "borderRadius": "6px 6px 0 0",
    "marginRight": "6px",
    "marginBottom": "4px",
    "whiteSpace": "nowrap",
    "display": "inline-block",
}

_TAB_SELECTED = {
    **_TAB_STYLE,
    "fontWeight": "bold",
    "color": COLORS["primary_dark"],
    "borderTop": f"3px solid {COLORS['primary']}",
    "backgroundColor": COLORS["background"],
}

_INNER_TAB_STYLE = {
    **_TAB_STYLE,
    "fontSize": "12px",
    "padding": "8px 12px",
}

_INNER_TAB_SELECTED = {
    **_TAB_SELECTED,
    "fontSize": "12px",
    "padding": "8px 12px",
}

def _split_title(title: str) -> Tuple[str, str]:
    """Return (group_key_or_label, table_label)."""
    if " · " in title:
        group, table = title.split(" · ", 1)
        return group.strip(), table.strip()
    return "results", title


def _group_display_name(group_key: str) -> str:
    return _GROUP_LABELS.get(group_key, group_key.replace("_", " ").title())


def _table_tab_label(table_label: str, n: int) -> str:
    short = table_label
    if len(short) > 40:
        short = short[:37] + "…"
    return f"{short}  ·  {n}" if n else short


def _build_table_tabs(
    items: List[Tuple[str, pd.DataFrame]],
    *,
    tabs_id: str,
    id_prefix: str,
    tab_style: dict,
    selected_style: dict,
) -> dcc.Tabs:
    tabs = []
    for i, (table_label, df) in enumerate(items):
        n = 0 if df is None else len(df)
        tabs.append(
            dcc.Tab(
                label=_table_tab_label(table_label, n),
                value=f"{id_prefix}-{i}",
                children=dataframe_table(
                    df, table_label, table_id=f"{id_prefix}-dt-{i}"
                ),
                style=tab_style,
                selected_style=selected_style,
            )
        )
    return dcc.Tabs(
        id=tabs_id,
        value=f"{id_prefix}-0",
        children=tabs,
        persistence=True,
        persistence_type="session",
        parent_style={
            "display": "flex",
            "flexWrap": "wrap",
            "gap": "4px",
            "borderBottom": f"1px solid {COLORS['border']}",
            "marginBottom": "4px",
        },
    )


def render_result_tables(tables: Dict[str, pd.DataFrame]) -> html.Div:
    """Render results with a title and grouped tabs (not one crowded strip)."""
    if not tables:
        return html.Div(
            "No results.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )

    # Group "method · table" titles; otherwise a single Results group.
    grouped: Dict[str, List[Tuple[str, pd.DataFrame]]] = {}
    order: List[str] = []
    for title, df in tables.items():
        group_key, table_label = _split_title(title)
        if group_key not in grouped:
            grouped[group_key] = []
            order.append(group_key)
        grouped[group_key].append((table_label, df))

    header = html.Div(
        [
            html.H3(
                "Analysis results",
                style={
                    "color": COLORS["text"],
                    "fontFamily": FONT_FAMILY,
                    "margin": "0 0 14px 0",
                    "fontSize": "20px",
                    "fontWeight": "bold",
                },
            ),
        ]
    )

    wrap_style = {
        "border": f"1px solid {COLORS['border']}",
        "borderRadius": "8px",
        "padding": "16px 16px 8px 16px",
        "backgroundColor": COLORS["background"],
        "boxShadow": f"0 1px 3px {COLORS['shadow']}",
        "overflowX": "auto",
        "maxWidth": "100%",
    }

    # One group only → flat table tabs (or single table)
    if len(order) == 1:
        group_key = order[0]
        items = grouped[group_key]
        group_name = _group_display_name(group_key)
        if len(items) == 1:
            title, df = items[0]
            return html.Div(
                [
                    header,
                    html.Div(
                        dataframe_table(df, title, table_id="mk-dt-0"),
                        style=wrap_style,
                    ),
                ],
                style={"marginTop": "8px"},
            )
        return html.Div(
            [
                header,
                html.Div(
                    [
                        html.H4(
                            group_name,
                            style={
                                "color": COLORS["text"],
                                "fontFamily": FONT_FAMILY,
                                "margin": "0 0 10px 0",
                                "fontSize": "15px",
                            },
                        ),
                        _build_table_tabs(
                            items,
                            tabs_id="mk-result-tabs",
                            id_prefix="mk-t",
                            tab_style=_INNER_TAB_STYLE,
                            selected_style=_INNER_TAB_SELECTED,
                        ),
                    ],
                    style=wrap_style,
                ),
            ],
            style={"marginTop": "8px"},
        )

    # Multiple analysis groups → outer section tabs, inner table tabs
    section_tabs = []
    for gi, group_key in enumerate(order):
        items = grouped[group_key]
        group_name = _group_display_name(group_key)
        n_tables = len(items)
        section_label = f"{group_name} ({n_tables})"
        if len(items) == 1:
            table_label, df = items[0]
            body = dataframe_table(
                df, table_label, table_id=f"mk-g{gi}-dt-0"
            )
        else:
            body = _build_table_tabs(
                items,
                tabs_id=f"mk-inner-tabs-{gi}",
                id_prefix=f"mk-g{gi}",
                tab_style=_INNER_TAB_STYLE,
                selected_style=_INNER_TAB_SELECTED,
            )
        section_tabs.append(
            dcc.Tab(
                label=section_label,
                value=f"section-{gi}",
                children=html.Div(body, style={"paddingTop": "12px"}),
                style=_TAB_STYLE,
                selected_style=_TAB_SELECTED,
            )
        )

    return html.Div(
        [
            header,
            html.Div(
                [
                    dcc.Tabs(
                        id="mk-section-tabs",
                        value="section-0",
                        children=section_tabs,
                        persistence=True,
                        persistence_type="session",
                        parent_style={
                            "display": "flex",
                            "flexWrap": "wrap",
                            "gap": "4px",
                            "borderBottom": f"1px solid {COLORS['border']}",
                            "marginBottom": "4px",
                        },
                    )
                ],
                style=wrap_style,
            ),
        ],
        style={"marginTop": "8px"},
    )

