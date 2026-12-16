"""
CSV export helpers for forecast verification tables and figure JSON.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Dict, List

import numpy as np


def _rows_to_csv(rows: List[Dict]) -> str:
    if not rows:
        return ""
    # Preserve key order from first row; union with later keys
    fieldnames: List[str] = list(rows[0].keys())
    for row in rows[1:]:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        clean = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)):
                clean[k] = "" if not np.isfinite(v) else float(v)
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = v
        writer.writerow(clean)
    return buf.getvalue()


def verification_to_csv_bundle(verification: Dict) -> Dict[str, str]:
    """
    Return CSV strings keyed by table name.

    Keys: summary, lead_skill, reliability
    """
    from .probabilistic import verification_export_rows

    tables = verification_export_rows(verification or {})
    return {name: _rows_to_csv(rows) for name, rows in tables.items()}


def figure_to_json(fig) -> str:
    """Serialize a Plotly figure for download."""
    if fig is None:
        return "{}"
    try:
        return json.dumps(fig.to_plotly_json(), indent=2)
    except Exception:
        return "{}"
