"""
Callbacks for Anomaly Detection dashboard.

Upper/lower threshold outliers (Z-Score ±2σ, Modified Z), Rate-of-Change jumps,
Pettitt change-point, and pickable flagged points (checklist + plot box-select).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, html, no_update

from src.changepoint import detect_pettitt
from src.data_loading.utils import polars_to_pandas
from src.utils.dashboard_styles import COLORS, PLOTLY_FONT

from .changepoint_figures import create_changepoint_figure, create_changepoint_summary
from .constants import CORE_METHODS
from .detect import build_event_rows, detect_anomalies
from .figures import create_anomaly_figure
from .resample_series import aggregate_series
from .tables import (
    checklist_options_from_rows,
    create_events_table,
    create_picked_summary,
    create_summary_table,
)

# Detection always runs on every sampled point (no silent thinning). Raw data above
# this size falls back to daily means so the plot stays responsive.
MAX_ANOMALY_POINTS = 100_000
MAX_CHANGEPOINT_POINTS = 800


def _to_frame_columns(data, columns) -> pd.DataFrame:
    cols = list(dict.fromkeys(columns))
    if isinstance(data, pd.DataFrame):
        missing = [c for c in cols if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        df = data[cols].copy()
    else:
        try:
            import polars as pl

            if isinstance(data, pl.DataFrame):
                present = [c for c in cols if c in data.columns]
                df = polars_to_pandas(data.select(present))
            else:
                df = polars_to_pandas(data)[cols]
        except Exception:
            df = polars_to_pandas(data)[cols]
    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    return df.dropna(subset=["DateTime"]).sort_values("DateTime")


def _cap_series(times, values, max_n: int):
    times = np.asarray(times)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n <= max_n:
        return times, values
    idx = np.linspace(0, n - 1, max_n).astype(int)
    return times[idx], values[idx]


def register_callbacks(app, data, well_columns):
    @app.callback(
        [
            Output("anomaly-plot", "figure"),
            Output("anomaly-summary", "children"),
            Output("anomaly-events", "children"),
            Output("anomaly-changepoint-plot", "figure"),
            Output("anomaly-changepoint-summary", "children"),
            Output("anomaly-status", "children"),
            Output("anomaly-events-store", "data"),
            Output("anomaly-pick-checklist", "options"),
            Output("anomaly-pick-checklist", "value"),
        ],
        Input("anomaly-run-button", "n_clicks"),
        State("anomaly-series", "value"),
        State("anomaly-methods", "value"),
        State("anomaly-sample-freq", "value"),
        prevent_initial_call=True,
    )
    def run_detection(n_clicks, series_name, methods, sample_freq):
        if not n_clicks:
            return (no_update,) * 9

        empty = go.Figure()
        empty.update_layout(template="plotly_white", font=PLOTLY_FONT, height=420)

        try:
            if not series_name:
                raise ValueError("Select a series")

            df = _to_frame_columns(data, ["DateTime", series_name])
            if series_name not in df.columns:
                raise ValueError(f"Series '{series_name}' not found")

            work = df[["DateTime", series_name]].dropna()
            if len(work) < 10:
                raise ValueError("Need at least 10 valid points for anomaly detection")

            raw_times = work["DateTime"].to_numpy()
            raw_values = pd.to_numeric(work[series_name], errors="coerce").to_numpy(
                dtype=float
            )
            mask_ok = np.isfinite(raw_values)
            raw_times, raw_values = raw_times[mask_ok], raw_values[mask_ok]

            freq = sample_freq or "D"
            if freq == "raw" and len(raw_values) > MAX_ANOMALY_POINTS:
                freq = "D"

            times, values = aggregate_series(raw_times, raw_values, freq=freq)
            if len(values) > MAX_ANOMALY_POINTS:
                raise ValueError(
                    f"{len(values):,} points after sampling ({freq}) is too many; "
                    "choose a coarser sampling (weekly or monthly)."
                )
            if len(values) < 10:
                raise ValueError(
                    f"Need ≥ 10 points after sampling ({freq}); got {len(values)}"
                )

            freq_label = {
                "raw": "raw",
                "D": "daily",
                "W": "weekly",
                "ME": "monthly",
            }.get(freq, str(freq))

            result = detect_anomalies(values, times=times)
            methods = methods or list(CORE_METHODS)
            methods = [m for m in methods if m in CORE_METHODS] or list(CORE_METHODS)

            rows = build_event_rows(
                times, values, result, methods=methods, value_label=series_name
            )
            fig = create_anomaly_figure(
                times,
                values,
                result,
                title=f"Anomaly Detection — {series_name} ({freq_label})",
                yaxis_title=series_name,
                methods=methods,
                event_rows=rows,
            )
            summary = create_summary_table(
                result["stats"], result["masks"], methods=methods
            )
            events = create_events_table(rows, value_label=series_name)

            cp_times, cp_values = _cap_series(times, values, MAX_CHANGEPOINT_POINTS)
            pettitt = detect_pettitt(cp_values, times=cp_times)
            pettitt["n_series"] = int(len(values))
            cp_fig = create_changepoint_figure(
                cp_times,
                cp_values,
                pettitt=pettitt,
                cusum=None,
                title=f"Change-point (Pettitt) — {series_name} ({freq_label})",
                yaxis_title=series_name,
            )
            cp_summary = create_changepoint_summary(pettitt, cusum=None)

            opts = checklist_options_from_rows(rows, value_label=series_name)
            # No status chatter on success — plot / table / badges are enough.
            return fig, summary, events, cp_fig, cp_summary, "", rows, opts, []
        except Exception as exc:
            empty.update_layout(
                annotations=[
                    dict(
                        text=str(exc),
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color=COLORS["danger"], size=14),
                    )
                ]
            )
            status = html.Span(
                str(exc), style={"color": COLORS["danger"], "fontWeight": "bold"}
            )
            empty_events = create_events_table([], value_label="Value")
            return empty, html.Div(), empty_events, empty, html.Div(), status, [], [], []

    @app.callback(
        Output("anomaly-picked-summary", "children"),
        Input("anomaly-pick-checklist", "value"),
        State("anomaly-events-store", "data"),
        prevent_initial_call=True,
    )
    def summarise_picks(picked_ids, rows):
        return create_picked_summary(rows or [], picked_ids)

    @app.callback(
        Output("anomaly-pick-checklist", "value", allow_duplicate=True),
        Input("anomaly-plot", "selectedData"),
        State("anomaly-events-store", "data"),
        State("anomaly-pick-checklist", "value"),
        prevent_initial_call=True,
    )
    def pick_from_plot(selected_data, rows, current):
        if not selected_data or not rows:
            return no_update
        current = list(current or [])
        valid_ids = {r["id"] for r in rows if "id" in r}
        by_index = {int(r["index"]): r["id"] for r in rows if "index" in r and "id" in r}
        added = False
        for pt in selected_data.get("points", []):
            cd = pt.get("customdata")
            pid = None
            if isinstance(cd, (list, tuple)) and len(cd) >= 2:
                pid = cd[1]
            elif isinstance(cd, (list, tuple)) and len(cd) >= 1:
                try:
                    pid = by_index.get(int(cd[0]))
                except (TypeError, ValueError):
                    pid = None
            if pid and pid in valid_ids and pid not in current:
                current.append(pid)
                added = True
                continue
            yv = pt.get("y")
            if yv is None:
                continue
            for r in rows:
                if abs(float(r.get("Value", 0)) - float(yv)) < 1e-9:
                    if r["id"] not in current:
                        current.append(r["id"])
                        added = True
                    break
        return current if added else no_update
