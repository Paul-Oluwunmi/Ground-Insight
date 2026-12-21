"""Export clustering tables to Excel or CSV."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.utils.dashboard_styles import COLORS

ALL_TABLES = "__all__"


def export_table_options(tables: Dict[str, pd.DataFrame]):
    options = [{"label": "All tables", "value": ALL_TABLES}]
    for title in tables or {}:
        options.append({"label": title, "value": title})
    return options


def select_tables(tables: Dict[str, pd.DataFrame], selection: Optional[str]):
    if not tables:
        return {}
    if selection in (None, ALL_TABLES):
        return tables
    if selection in tables:
        return {selection: tables[selection]}
    return {}


def tables_to_store(tables: Dict[str, pd.DataFrame]) -> dict:
    payload = {}
    for title, df in (tables or {}).items():
        if df is None:
            payload[title] = {"columns": [], "data": []}
            continue
        work = df.copy()
        records = work.where(pd.notnull(work), None).to_dict("records")
        payload[title] = {"columns": list(work.columns), "data": records}
    return payload


def store_to_frames(payload: Optional[dict]) -> Dict[str, pd.DataFrame]:
    frames = {}
    for title, block in (payload or {}).items():
        cols = block.get("columns") or []
        data = block.get("data") or []
        frames[title] = pd.DataFrame(data, columns=cols)
    return frames


def build_csv_bytes(tables: Dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for title, df in tables.items():
            name = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in title).strip()
            zf.writestr(f"{name or 'table'}.csv", df.to_csv(index=False).encode("utf-8"))
    return buf.getvalue()


def build_excel_bytes(tables: Dict[str, pd.DataFrame]) -> bytes:
    wb = Workbook()
    wb.remove(wb.active)
    header_fill = PatternFill("solid", fgColor=COLORS["primary"].replace("#", ""))
    header_font = Font(bold=True, color="FFFFFF", name="Arial")
    for title, df in tables.items():
        sheet = wb.create_sheet(title[:31] or "Sheet")
        for c, col in enumerate(df.columns, start=1):
            cell = sheet.cell(1, c, col)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="left")
        for r, row in enumerate(df.itertuples(index=False), start=2):
            for c, val in enumerate(row, start=1):
                sheet.cell(r, c, None if pd.isna(val) else val)
        for c, col in enumerate(df.columns, start=1):
            sheet.column_dimensions[get_column_letter(c)].width = min(28, max(12, len(str(col)) + 4))
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_filename(kind: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return f"groundwater_clustering_{stamp}.{kind}"
