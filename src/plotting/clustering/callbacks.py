"""Callbacks for Groundwater Clustering."""

from dash import Input, Output, State, dcc, html, no_update

from .compute import run_clustering
from .constants import ALL_WELLS, AUTO_K, K_METHODS, METHOD_LABELS, MODE_LABELS
from .export import (
    ALL_TABLES,
    build_csv_bytes,
    build_excel_bytes,
    export_filename,
    export_table_options,
    select_tables,
    store_to_frames,
    tables_to_store,
)
from .figures import (
    _title,
    empty_figure,
    hydrograph_figure,
    k_search_figure,
    pca_figure,
    year_month_figure,
    cluster_year_figure,
    cluster_heatmap_figure,
)
from .styles import COLORS
from .tables import render_result_tables

_EXPORT_HIDDEN = {
    "display": "none",
    "flexDirection": "column",
    "alignItems": "center",
    "marginTop": "24px",
    "padding": "16px",
    "border": f"1px solid {COLORS['border']}",
    "borderRadius": "8px",
    "backgroundColor": COLORS["light"],
}
_EXPORT_SHOWN = {**_EXPORT_HIDDEN, "display": "flex"}


def _choice_label(mode, method) -> str:
    mode_label = MODE_LABELS.get(mode, mode or "Sites")
    method_label = METHOD_LABELS.get(method, method or "K-Means")
    return f"{mode_label} · {method_label}"


def _parse_k(k_value):
    text = str(k_value or "").strip()
    if text.lower() == AUTO_K:
        return AUTO_K
    try:
        value = int(text)
    except (TypeError, ValueError):
        return 3
    return value if value >= 2 else 3


def _k_text(k_value) -> str:
    parsed = _parse_k(k_value)
    return "Auto k" if parsed == AUTO_K else f"k = {parsed}"


_KS_SHOWN = {"display": "block", "marginBottom": "28px"}
_KS_HIDDEN = {"display": "none", "marginBottom": "28px"}


def _wells_for_run(mode, wells, well_columns):
    if mode == "years":
        if isinstance(wells, (list, tuple)):
            picked = next((w for w in wells if w in well_columns), None)
            return picked or (well_columns[0] if well_columns else None)
        if wells in well_columns:
            return wells
        return well_columns[0] if well_columns else None
    if not isinstance(wells, (list, tuple)):
        return [ALL_WELLS]
    return list(wells) or [ALL_WELLS]


def _stamp(fig, label: str):
    title = ""
    try:
        title = fig.layout.title.text or ""
    except Exception:
        title = ""
    if label and title and label not in str(title):
        fig.update_layout(title=_title(f"{title} — {label}"))
    elif label and not title:
        fig.update_layout(title=_title(label))
    return fig


def register_callbacks(app, data, well_columns):
    @app.callback(
        Output("cl-selection", "children"),
        Input("cl-mode", "value"),
        Input("cl-method", "value"),
        Input("cl-k", "value"),
        Input("cl-store", "data"),
    )
    def show_selection(mode, method, k_value, payload):
        chosen = _choice_label(mode, method)
        if method in K_METHODS:
            selected = f"Selected {chosen} · {_k_text(k_value)}."
        else:
            selected = f"Selected {chosen}."
        plot = (payload or {}).get("plot") or {}
        ran = plot.get("choice")
        ran_k = plot.get("k")
        current_k = AUTO_K if _parse_k(k_value) == AUTO_K else str(_parse_k(k_value))
        k_changed = method in K_METHODS and ran_k is not None and str(ran_k) != str(current_k)
        if ran and (ran != chosen or k_changed):
            return f"{selected} Updating plots for the current selection."
        return selected

    @app.callback(
        Output("cl-wells", "options"),
        Output("cl-wells", "value"),
        Output("cl-wells", "multi"),
        Input("cl-mode", "value"),
        State("cl-wells", "value"),
    )
    def sync_well_control(mode, current):
        current_list = current if isinstance(current, (list, tuple)) else ([current] if current else [])
        if mode == "years":
            options = [{"label": w, "value": w} for w in well_columns]
            picked = next((w for w in current_list if w in well_columns), None)
            value = picked or (well_columns[0] if well_columns else None)
            return options, value, False
        options = [{"label": "All wells", "value": ALL_WELLS}] + [
            {"label": w, "value": w} for w in well_columns
        ]
        # Years mode stores a single well name; restore the network when leaving it.
        if not isinstance(current, (list, tuple)):
            return options, [ALL_WELLS], True
        allowed = {ALL_WELLS, *well_columns}
        kept = [w for w in current if w in allowed]
        value = kept or [ALL_WELLS]
        return options, value, True

    @app.callback(
        [
            Output("cl-pca", "figure"),
            Output("cl-cluster-years", "figure"),
            Output("cl-years", "figure"),
            Output("cl-cluster-heat", "figure"),
            Output("cl-hydro", "figure"),
            Output("cl-ks", "figure"),
            Output("cl-ks-wrap", "style"),
            Output("cl-tables", "children"),
            Output("cl-status", "children"),
            Output("cl-store", "data"),
            Output("cl-export-bar", "style"),
            Output("cl-export-table", "options"),
            Output("cl-export-table", "value"),
            Output("cl-plot-well", "value"),
        ],
        [
            Input("cl-run", "n_clicks"),
            Input("cl-mode", "value"),
            Input("cl-wells", "value"),
            Input("cl-method", "value"),
            Input("cl-k", "value"),
            Input("cl-dates", "start_date"),
            Input("cl-dates", "end_date"),
            Input("cl-year", "value"),
            Input("cl-season", "value"),
            Input("cl-resample", "value"),
            Input("cl-rolling", "value"),
            Input("cl-window", "value"),
            Input("cl-rain", "value"),
            Input("cl-eps", "value"),
            Input("cl-min-samples", "value"),
        ],
        State("cl-plot-well", "value"),
        prevent_initial_call=True,
    )
    def run_and_show(
        n_clicks,
        mode,
        wells,
        method,
        k_value,
        start,
        end,
        year,
        season,
        resample,
        rolling,
        window,
        rain,
        eps,
        min_samples,
        plot_well,
    ):
        empty_opts = [{"label": "All tables", "value": ALL_TABLES}]
        blank = empty_figure()
        wells = _wells_for_run(mode, wells, well_columns)
        try:
            n_clusters = _parse_k(k_value)
            try:
                win = int(window) if window not in (None, "") else 7
            except (TypeError, ValueError):
                win = 7
            try:
                eps_val = float(eps) if eps not in (None, "") else None
            except (TypeError, ValueError):
                eps_val = None
            try:
                min_s = int(min_samples) if min_samples not in (None, "") else 5
            except (TypeError, ValueError):
                min_s = 5

            result = run_clustering(
                data,
                well_columns,
                mode=mode,
                wells=wells,
                method=method,
                n_clusters=n_clusters,
                start=start,
                end=end,
                year=year,
                season=season,
                resample_freq=resample,
                use_rolling_mean=(rolling or "yes") == "yes",
                rolling_window=win,
                include_rainfall=(rain or "no") == "yes",
                eps=eps_val,
                min_samples=min_s,
            )
            display = plot_well if plot_well in result["wells"] else result["wells"][0]
            tables = result["tables"]
            choice = _choice_label(result["mode"], result["method"])
            payload = {
                "tables": tables_to_store(tables),
                "plot": {
                    "mode": result["mode"],
                    "method": result["method"],
                    "choice": choice,
                    "k": AUTO_K if n_clusters == AUTO_K else str(n_clusters),
                    "wells": result["wells"],
                    "labelled": result["labelled"].to_dict("list"),
                    "frame_index": [ts.isoformat() for ts in result["frame"].index],
                    "frame": {
                        c: result["frame"][c].tolist()
                        for c in result["frame"].columns
                    },
                },
            }
            return (
                _stamp(pca_figure(result["labelled"], result["explained"]), choice),
                _stamp(cluster_year_figure(result.get("cluster_years")), choice),
                _stamp(year_month_figure(result, display), choice),
                _stamp(cluster_heatmap_figure(result), choice),
                _stamp(hydrograph_figure(result, display), choice),
                _stamp(k_search_figure(result["fit"]["k_search"]), choice),
                _KS_SHOWN if n_clusters == AUTO_K and method in K_METHODS else _KS_HIDDEN,
                render_result_tables(tables),
                html.Span(
                    result["status"],
                    style={"color": COLORS["success"], "fontWeight": "bold"},
                ),
                payload,
                _EXPORT_SHOWN,
                export_table_options(tables),
                ALL_TABLES,
                display,
            )
        except Exception as exc:
            msg = str(exc)
            return (
                empty_figure(msg),
                blank,
                blank,
                blank,
                blank,
                blank,
                _KS_HIDDEN,
                html.Div(),
                html.Span(msg, style={"color": COLORS["danger"], "fontWeight": "bold"}),
                None,
                _EXPORT_HIDDEN,
                empty_opts,
                ALL_TABLES,
                plot_well,
            )

    @app.callback(
        Output("cl-hydro", "figure", allow_duplicate=True),
        Output("cl-years", "figure", allow_duplicate=True),
        Input("cl-plot-well", "value"),
        State("cl-store", "data"),
        prevent_initial_call=True,
    )
    def update_hydrograph(plot_well, payload):
        if not payload or not payload.get("plot"):
            return no_update, no_update
        import pandas as pd

        plot = payload["plot"]
        frame = pd.DataFrame(plot["frame"], index=pd.to_datetime(plot["frame_index"]))
        labelled = pd.DataFrame(plot["labelled"])
        result = {
            "frame": frame,
            "labelled": labelled,
            "mode": plot["mode"],
            "wells": plot["wells"],
        }
        choice = plot.get("choice") or ""
        return (
            _stamp(hydrograph_figure(result, plot_well), choice),
            _stamp(year_month_figure(result, plot_well), choice),
        )

    @app.callback(
        Output("cl-download-excel", "data"),
        Output("cl-export-status", "children"),
        Input("cl-save-excel", "n_clicks"),
        State("cl-store", "data"),
        State("cl-export-table", "value"),
        prevent_initial_call=True,
    )
    def save_excel(n_clicks, payload, selection):
        if not n_clicks or not payload:
            return no_update, no_update
        tables = select_tables(store_to_frames(payload.get("tables")), selection)
        if not tables:
            return no_update, "Nothing to save."
        return (
            dcc.send_bytes(build_excel_bytes(tables), export_filename("xlsx")),
            "Excel saved.",
        )

    @app.callback(
        Output("cl-download-csv", "data"),
        Output("cl-export-status", "children", allow_duplicate=True),
        Input("cl-save-csv", "n_clicks"),
        State("cl-store", "data"),
        State("cl-export-table", "value"),
        prevent_initial_call=True,
    )
    def save_csv(n_clicks, payload, selection):
        if not n_clicks or not payload:
            return no_update, no_update
        tables = select_tables(store_to_frames(payload.get("tables")), selection)
        if not tables:
            return no_update, "Nothing to save."
        return (
            dcc.send_bytes(build_csv_bytes(tables), export_filename("zip")),
            "CSV saved.",
        )
