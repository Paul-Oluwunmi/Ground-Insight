"""
Export Interactive Mann-Kendall result tables to Excel (styled) or CSV (zip).

Excel keeps display colours for trends and NZ seasons; CSV is plain data.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.utils.dashboard_styles import COLORS
from src.utils.seasons import SEASON_COLORS

from .tables import _prepare_display

ALL_TABLES = "__all__"

_SEASON_NAMES = ("Summer", "Autumn", "Winter", "Spring")
_TREND_COLS = {"trend", "interpretation", "year 1 trend", "year 2 trend"}
_SEASON_COLS = {
    "season",
    "period",
    "min season",
    "max season",
    "overall max season",
    "overall min season",
}


def export_table_options(tables: Dict[str, pd.DataFrame]) -> List[dict]:
    """Dropdown options: All tables + each result table title."""
    options = [{"label": "All tables", "value": ALL_TABLES}]
    for title in (tables or {}):
        options.append({"label": title, "value": title})
    return options


def select_tables_for_export(
    frames: Dict[str, pd.DataFrame], selection: Optional[str]
) -> Dict[str, pd.DataFrame]:
    """Return all frames, or only the chosen table."""
    if not frames:
        return {}
    if selection in (None, ALL_TABLES):
        return frames
    if selection in frames:
        return {selection: frames[selection]}
    return {}


def tables_to_store_payload(tables: Dict[str, pd.DataFrame]) -> dict:
    """JSON-safe payload for dcc.Store."""
    payload = {}
    for title, df in (tables or {}).items():
        if df is None:
            payload[title] = {"columns": [], "data": []}
            continue
        work, _ = _prepare_display(df)
        # Store with display column names (same as on screen)
        records = work.where(pd.notnull(work), None).to_dict("records")

        def _json_val(v):
            if v is None:
                return None
            try:
                if pd.isna(v):
                    return None
            except (TypeError, ValueError):
                pass
            if hasattr(v, "isoformat"):
                try:
                    return v.isoformat()
                except Exception:
                    return str(v)
            if hasattr(v, "item"):
                try:
                    return v.item()
                except Exception:
                    pass
            if isinstance(v, (float, int, str, bool)):
                return v
            return str(v)

        clean = [{k: _json_val(v) for k, v in row.items()} for row in records]
        payload[title] = {
            "columns": [str(c) for c in work.columns],
            "data": clean,
        }
    return payload


def store_payload_to_frames(payload: Optional[dict]) -> Dict[str, pd.DataFrame]:
    if not payload:
        return {}
    out: Dict[str, pd.DataFrame] = {}
    for title, block in payload.items():
        cols = block.get("columns") or []
        data = block.get("data") or []
        out[title] = pd.DataFrame(data, columns=cols) if cols else pd.DataFrame(data)
    return out


def _safe_sheet_name(title: str, used: set) -> str:
    name = re.sub(r'[\\/*?:\[\]]', "-", title)
    name = name.replace(" · ", " - ").strip() or "Sheet"
    name = name[:31]
    base = name
    i = 2
    while name in used:
        suffix = f"_{i}"
        name = (base[: 31 - len(suffix)] + suffix)[:31]
        i += 1
    used.add(name)
    return name


def _safe_filename(stem: str, ext: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^\w\-]+", "_", stem).strip("_") or "mann_kendall"
    return f"{safe}_{stamp}.{ext}"


def _hex_to_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return h.upper() if len(h) == 6 else "000000"


def _trend_font_color(value) -> Optional[str]:
    text = str(value).lower()
    if "increasing" in text:
        return _hex_to_rgb(COLORS["success"])
    if "decreasing" in text:
        return _hex_to_rgb(COLORS["danger"])
    if "no trend" in text or "no_trend" in text:
        return _hex_to_rgb(COLORS["text_hint"])
    return None


def _season_fill_color(value) -> Optional[str]:
    text = str(value)
    for season, color in SEASON_COLORS.items():
        if season in text:
            # Soft tint: blend toward white by using light alpha approximation
            # openpyxl needs solid hex — use lighter variants
            light = {
                "Summer": "FFE8DC",
                "Autumn": "E8D5C4",
                "Winter": "D6E6F2",
                "Spring": "D9F5D9",
            }.get(season)
            return light or _hex_to_rgb(color)
    return None


def _season_font_color(value) -> Optional[str]:
    text = str(value)
    for season, color in SEASON_COLORS.items():
        if season in text:
            return _hex_to_rgb(color)
    return None


def build_excel_bytes(tables: Dict[str, pd.DataFrame]) -> Tuple[bytes, str]:
    """
    One workbook: one sheet per displayed table, styled like the dashboard.
    Returns (file_bytes, filename).
    """
    wb = Workbook()
    # remove default sheet after we add real ones
    default = wb.active
    used_names: set = set()
    thin = Border(
        left=Side(style="thin", color="DEE2E6"),
        right=Side(style="thin", color="DEE2E6"),
        top=Side(style="thin", color="DEE2E6"),
        bottom=Side(style="thin", color="DEE2E6"),
    )
    header_fill = PatternFill(
        "solid", fgColor=_hex_to_rgb(COLORS["primary"])
    )
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=11)
    body_font = Font(name="Arial", size=10, color=_hex_to_rgb(COLORS["text"]))
    odd_fill = PatternFill("solid", fgColor="F8F9FA")

    first = True
    for title, df in tables.items():
        work = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        if work.empty and not list(work.columns):
            # still create a sheet noting empty
            pass

        sheet_name = _safe_sheet_name(title, used_names)
        if first:
            ws = default
            ws.title = sheet_name
            first = False
        else:
            ws = wb.create_sheet(sheet_name)

        # Title row
        ws.merge_cells(
            start_row=1,
            start_column=1,
            end_row=1,
            end_column=max(1, len(work.columns) or 1),
        )
        title_cell = ws.cell(1, 1, title)
        title_cell.font = Font(
            bold=True, name="Arial", size=13, color=_hex_to_rgb(COLORS["text"])
        )
        title_cell.alignment = Alignment(vertical="center")
        ws.row_dimensions[1].height = 22

        if work.empty:
            ws.cell(3, 1, "No rows for this table.")
            continue

        # Header
        for c, col in enumerate(work.columns, start=1):
            cell = ws.cell(3, c, str(col))
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            cell.border = thin

        col_keys = [str(c).lower() for c in work.columns]

        # Data
        for r, (_, row) in enumerate(work.iterrows(), start=4):
            for c, col in enumerate(work.columns, start=1):
                value = row[col]
                if pd.isna(value):
                    value = ""
                cell = ws.cell(r, c, value if not isinstance(value, float) else value)
                cell.font = body_font
                cell.border = thin
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if (r - 4) % 2 == 1:
                    cell.fill = odd_fill

                key = col_keys[c - 1]
                # Trend colouring
                if key in _TREND_COLS or "trend" in key:
                    color = _trend_font_color(value)
                    if color:
                        cell.font = Font(
                            name="Arial", size=10, bold=True, color=color
                        )
                # Season colouring
                if key in _SEASON_COLS or "season" in key:
                    fill = _season_fill_color(value)
                    font_c = _season_font_color(value)
                    if fill:
                        cell.fill = PatternFill("solid", fgColor=fill)
                    if font_c:
                        cell.font = Font(
                            name="Arial", size=10, bold=True, color=font_c
                        )
                # Significant p-value
                if key in {"p-value", "year 1 p-value", "year 2 p-value"}:
                    try:
                        if float(value) < 0.05:
                            cell.font = Font(
                                name="Arial",
                                size=10,
                                bold=True,
                                color=_hex_to_rgb(COLORS["success"]),
                            )
                    except (TypeError, ValueError):
                        pass

        # Column widths
        for c, col in enumerate(work.columns, start=1):
            key = str(col).lower()
            if key in {"interpretation", "error", "error message"}:
                width = 36
            elif key in {"well", "period", "block"}:
                width = 16
            else:
                width = max(12, min(22, len(str(col)) + 2))
            ws.column_dimensions[get_column_letter(c)].width = width

        ws.freeze_panes = "A4"
        ws.auto_filter.ref = (
            f"A3:{get_column_letter(len(work.columns))}{3 + len(work)}"
        )

    if first:
        # no tables at all
        default.title = "Empty"
        default["A1"] = "No tables to export."

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue(), _safe_filename("mann_kendall_results", "xlsx")


def _safe_csv_name(title: str, used: set) -> str:
    fname = re.sub(r'[\\/*?:\[\]<>|"]', "-", title).replace(" · ", " - ")
    fname = re.sub(r"\s+", " ", fname).strip() or "table"
    fname = fname[:80]
    base = fname
    i = 2
    while f"{fname}.csv" in used:
        suffix = f"_{i}"
        fname = (base[: 80 - len(suffix)] + suffix)
        i += 1
    name = f"{fname}.csv"
    used.add(name)
    return name


def build_csv_zip_bytes(tables: Dict[str, pd.DataFrame]) -> Tuple[bytes, str]:
    """Zip of one CSV per displayed table (plain data; colours only in Excel)."""
    buf = io.BytesIO()
    used: set = set()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if not tables:
            zf.writestr("empty.txt", "No tables to export.\n")
        for title, df in tables.items():
            work = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
            fname = _safe_csv_name(title, used)
            csv_buf = io.StringIO()
            work.to_csv(csv_buf, index=False)
            zf.writestr(fname, csv_buf.getvalue())
    buf.seek(0)
    return buf.getvalue(), _safe_filename("mann_kendall_results", "zip")


def build_csv_bytes(tables: Dict[str, pd.DataFrame]) -> Tuple[bytes, str]:
    """
    One table → single .csv; several tables → .zip of CSVs.
    """
    if len(tables) == 1:
        title, df = next(iter(tables.items()))
        work = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        stem = re.sub(r"[^\w\-]+", "_", title.replace(" · ", "_")).strip("_") or "table"
        return work.to_csv(index=False).encode("utf-8"), _safe_filename(stem[:60], "csv")
    return build_csv_zip_bytes(tables)
