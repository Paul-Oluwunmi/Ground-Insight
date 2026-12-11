"""
Callbacks for Environmental Data Processing dashboard.
"""

from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, html, no_update

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, PLOTLY_FONT

from ..extract import extract_bbox_timeseries, extract_point_timeseries
from ..inventory import dataset_inventory
from ..open_dataset import open_environmental_dataset

# Process-local cache so we do not serialise xarray objects into dcc.Store.
_DATASET_CACHE: Dict[str, object] = {}
# Full extracted pandas frame for session publish (dcc.Store only keeps a preview).
_EXTRACT_FRAME: Dict[str, pd.DataFrame] = {"frame": None}


def _cache_get(path: str):
    return _DATASET_CACHE.get(path)


def _cache_put(path: str, ds) -> None:
    # Replace any previous handle for this path
    old = _DATASET_CACHE.pop(path, None)
    if old is not None and hasattr(old, "close"):
        try:
            old.close()
        except Exception:
            pass
    _DATASET_CACHE[path] = ds


def _set_extract_frame(frame: Optional[pd.DataFrame]) -> None:
    _EXTRACT_FRAME["frame"] = None if frame is None else frame.copy()


def _get_extract_frame() -> Optional[pd.DataFrame]:
    frame = _EXTRACT_FRAME.get("frame")
    return None if frame is None else frame


def _inventory_table(inv: dict) -> html.Div:
    coords = inv.get("coordinates") or {}
    vars_rows = inv.get("variables") or []

    coord_txt = ", ".join(
        f"{role}={name}" for role, name in coords.items() if name
    ) or "none detected"

    body = []
    for i, row in enumerate(vars_rows):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(row["name"], style=_td()),
                    html.Td(str(row["dims"]), style=_td()),
                    html.Td(str(row["shape"]), style=_td()),
                    html.Td(row.get("units") or "—", style=_td()),
                    html.Td(row.get("long_name") or "—", style=_td()),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Div(
        [
            html.H4("Dataset inventory", style={"color": COLORS["text"], "fontFamily": FONT_FAMILY}),
            html.P(
                [
                    html.Strong("Source: "),
                    inv.get("source") or "—",
                    html.Br(),
                    html.Strong("Format / engine: "),
                    f"{inv.get('format')} / {inv.get('engine')}",
                    html.Br(),
                    html.Strong("Coordinates: "),
                    coord_txt,
                    html.Br(),
                    html.Strong("Dims: "),
                    str(inv.get("dims")),
                ],
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(h, style=_th())
                                for h in ("Variable", "Dims", "Shape", "Units", "Long name")
                            ]
                        )
                    ),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ]
    )


def _td():
    return {
        "padding": "8px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    }


def _th():
    return {
        **_td(),
        "backgroundColor": COLORS["light"],
        "fontWeight": "bold",
        "textAlign": "left",
    }


def _parse_resample(token: str):
    if not token or token == "none":
        return None, "mean"
    freq, how = token.split("_", 1)
    return freq, how


def register_callbacks(app):
    @app.callback(
        [
            Output("env-status", "children"),
            Output("env-inventory", "children"),
            Output("env-variable", "options"),
            Output("env-variable", "value"),
            Output("env-dataset-store", "data"),
        ],
        Input("env-open-button", "n_clicks"),
        State("env-file-path", "value"),
        prevent_initial_call=True,
    )
    def open_file(n_clicks, path):
        if not n_clicks:
            return no_update, no_update, no_update, no_update, no_update
        path = (path or "").strip()
        if not path:
            msg = html.Span(
                "Enter a file path first.",
                style={"color": COLORS["danger"], "fontWeight": "bold"},
            )
            return msg, html.Div(), [], None, None
        try:
            ds = open_environmental_dataset(path)
            _cache_put(path, ds)
            inv = dataset_inventory(ds)
            options = [{"label": v["name"], "value": v["name"]} for v in inv["variables"]]
            value = options[0]["value"] if options else None
            status = html.Span(
                f"Opened {inv.get('format')} via {inv.get('engine')} "
                f"({len(options)} variables).",
                style={"color": COLORS["success"], "fontWeight": "bold"},
            )
            return status, _inventory_table(inv), options, value, {"path": path}
        except Exception as exc:
            status = html.Span(str(exc), style={"color": COLORS["danger"], "fontWeight": "bold"})
            return status, html.Div(), [], None, None

    @app.callback(
        [
            Output("env-plot", "figure"),
            Output("env-extract-summary", "children"),
            Output("env-preview-table", "children"),
            Output("env-extracted-store", "data"),
        ],
        Input("env-extract-button", "n_clicks"),
        State("env-dataset-store", "data"),
        State("env-variable", "value"),
        State("env-mode", "value"),
        State("env-lat", "value"),
        State("env-lon", "value"),
        State("env-lat-min", "value"),
        State("env-lat-max", "value"),
        State("env-lon-min", "value"),
        State("env-lon-max", "value"),
        State("env-method", "value"),
        State("env-resample", "value"),
        State("env-unit", "value"),
        State("env-column", "value"),
        prevent_initial_call=True,
    )
    def extract_series(
        n_clicks,
        store,
        variable,
        mode,
        lat,
        lon,
        lat_min,
        lat_max,
        lon_min,
        lon_max,
        method,
        resample,
        unit,
        column,
    ):
        if not n_clicks:
            return no_update, no_update, no_update, no_update
        empty = go.Figure()
        empty.update_layout(template="plotly_white", font=PLOTLY_FONT, height=420)

        if not store or not store.get("path"):
            empty.update_layout(
                annotations=[
                    dict(
                        text="Open a dataset first.",
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color=COLORS["danger"]),
                    )
                ]
            )
            return empty, html.Div(), html.Div(), None

        path = store["path"]
        ds = _cache_get(path)
        if ds is None:
            try:
                ds = open_environmental_dataset(path)
                _cache_put(path, ds)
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
                            font=dict(color=COLORS["danger"]),
                        )
                    ]
                )
                return empty, html.Div(), html.Div(), None

        try:
            freq, how = _parse_resample(resample or "none")
            convert_to = None if (not unit or unit == "none") else unit
            col = (column or "").strip() or None
            mode = mode or "point"
            if mode == "bbox":
                frame = extract_bbox_timeseries(
                    ds,
                    variable=variable,
                    lat_min=float(lat_min),
                    lat_max=float(lat_max),
                    lon_min=float(lon_min),
                    lon_max=float(lon_max),
                    resample_freq=freq,
                    resample_how=how,
                    convert_to_unit=convert_to,
                    column_name=col,
                )
                title = (
                    f"{[c for c in frame.columns if c != 'DateTime'][0]} "
                    f"bbox ({lat_min},{lon_min})–({lat_max},{lon_max})"
                )
            else:
                frame = extract_point_timeseries(
                    ds,
                    variable=variable,
                    lat=float(lat),
                    lon=float(lon),
                    method=method or "nearest",
                    resample_freq=freq,
                    resample_how=how,
                    convert_to_unit=convert_to,
                    column_name=col,
                )
                title = f"{[c for c in frame.columns if c != 'DateTime'][0]} at ({lat}, {lon})"

            value_col = [c for c in frame.columns if c != "DateTime"][0]
            fig = go.Figure(
                data=[
                    go.Scatter(
                        x=frame["DateTime"],
                        y=frame[value_col],
                        mode="lines",
                        name=value_col,
                        line=dict(color=COLORS["primary"], width=2),
                    )
                ]
            )
            fig.update_layout(
                title=dict(
                    text=title,
                    x=0.5,
                    font=dict(size=18, **PLOTLY_FONT),
                ),
                xaxis_title="DateTime",
                yaxis_title=value_col,
                template="plotly_white",
                font=PLOTLY_FONT,
                height=480,
                margin=dict(l=60, r=30, t=70, b=50),
            )

            units = frame.attrs.get("units", "")
            summary = html.Div(
                [
                    html.H4(
                        "Extracted series",
                        style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
                    ),
                    html.P(
                        (
                            f"{len(frame)} rows · column `{value_col}` · mode={mode} · "
                            f"method={frame.attrs.get('extract_method')} · "
                            f"units={units or 'unspecified'}"
                        ),
                        style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
                    ),
                    html.P(
                        "Preview below (first 15 rows). Publish into the in-memory session "
                        "as mm_Rain (or keep the column name), then open "
                        "Forecasting / Drought / Anomaly without re-exporting CSV. "
                        "Longitudes are auto-aligned to the grid convention (0–360 or ±180).",
                        style={
                            "color": COLORS["text_hint"],
                            "fontSize": "13px",
                            "fontFamily": FONT_FAMILY,
                        },
                    ),
                ]
            )

            _set_extract_frame(frame)
            try:
                from src.session import get_workspace

                get_workspace().set_extracted(
                    frame,
                    meta={
                        "path": path,
                        "variable": variable,
                        "mode": mode,
                        "lat": float(lat) if mode != "bbox" else None,
                        "lon": float(lon) if mode != "bbox" else None,
                        "method": method or "nearest",
                        "units": units,
                    },
                )
            except Exception:
                pass

            preview = frame.head(15)
            table = html.Table(
                [
                    html.Thead(
                        html.Tr([html.Th(c, style=_th()) for c in preview.columns])
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(
                                        (
                                            r[c].strftime("%Y-%m-%d %H:%M")
                                            if c == "DateTime"
                                            else f"{r[c]:.6g}"
                                            if isinstance(r[c], float)
                                            else str(r[c])
                                        ),
                                        style=_td(),
                                    )
                                    for c in preview.columns
                                ]
                            )
                            for _, r in preview.iterrows()
                        ]
                    ),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            )

            # Store JSON-serialisable preview + path metadata (not full series if huge)
            store_payload = {
                "path": path,
                "column": value_col,
                "n": int(len(frame)),
                "preview": preview.assign({"DateTime": str}).to_dict("records"),
            }
            return fig, summary, table, store_payload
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
            return empty, html.Span(str(exc), style={"color": COLORS["danger"]}), html.Div(), None

    @app.callback(
        Output("env-session-status", "children"),
        Input("env-extract-button", "n_clicks"),
        Input("env-publish-rain-btn", "n_clicks"),
        Input("env-publish-col-btn", "n_clicks"),
    )
    def refresh_session_status(_extract, _rain, _col):
        from src.session import get_workspace

        ws = get_workspace()
        tone = COLORS["success"] if ws.has_wells() else COLORS["warning"]
        return html.Span(
            ws.status_text(),
            style={"color": tone, "fontWeight": "bold", "fontFamily": FONT_FAMILY},
        )

    @app.callback(
        Output("env-publish-status", "children"),
        Input("env-publish-rain-btn", "n_clicks"),
        Input("env-publish-col-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def publish_to_session(n_rain, n_col):
        from dash import ctx

        from src.session import get_workspace

        if not ctx.triggered_id:
            return no_update
        as_rainfall = ctx.triggered_id == "env-publish-rain-btn"
        ws = get_workspace()
        try:
            # Prefer workspace cached extract; fall back to module cache
            if not ws.has_extracted():
                frame = _get_extract_frame()
                if frame is not None:
                    ws.set_extracted(frame)
            if not ws.has_wells():
                return html.Span(
                    "No groundwater table in session. Load wells via the main menu first, "
                    "then publish again.",
                    style={"color": COLORS["danger"], "fontWeight": "bold"},
                )
            merged = ws.publish_extracted(as_rainfall=as_rainfall, how="outer")
            dest = "mm_Rain" if as_rainfall else ws.extracted_meta().get("column", "column")
            return html.Span(
                (
                    f"Published into session as '{dest}' — "
                    f"{len(merged)} rows, rainfall="
                    f"{'yes' if ws.has_rainfall() else 'no'}. "
                    "Close this dashboard and open Forecasting / Drought / Anomaly."
                ),
                style={"color": COLORS["success"], "fontWeight": "bold"},
            )
        except Exception as exc:
            return html.Span(
                str(exc),
                style={"color": COLORS["danger"], "fontWeight": "bold"},
            )
