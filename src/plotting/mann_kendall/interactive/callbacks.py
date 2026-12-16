"""Callbacks for Interactive Mann-Kendall dashboard."""

from dash import Input, Output, State, dcc, html, no_update

from .compute import (
    ALL_WELLS,
    DEFAULT_ALPHA,
    DEFAULT_IGNORE_ZEROS,
    DEFAULT_RESAMPLE,
    DEFAULT_ROLLING_WINDOW,
    DEFAULT_TE_OVERLAP,
    DEFAULT_TE_STEP,
    DEFAULT_TE_WINDOW,
    prepare_frame,
    run_method,
    well_series,
)
from .export import (
    ALL_TABLES,
    build_csv_bytes,
    build_excel_bytes,
    export_table_options,
    select_tables_for_export,
    store_payload_to_frames,
    tables_to_store_payload,
)
from .figures import create_level_figure, empty_figure
from .mk_extended import sen_slope_fit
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


def register_callbacks(app, data, well_columns, mapping_dict=None):
    """Register interactive Mann-Kendall callbacks."""

    @app.callback(
        [
            Output("mk-plot", "figure"),
            Output("mk-tables", "children"),
            Output("mk-status", "children"),
            Output("mk-results-store", "data"),
            Output("mk-export-bar", "style"),
            Output("mk-export-status", "children"),
            Output("mk-export-table", "options"),
            Output("mk-export-table", "value"),
        ],
        Input("mk-run-button", "n_clicks"),
        State("mk-method", "value"),
        State("mk-well", "value"),
        State("mk-use-rolling", "value"),
        State("mk-rolling-window", "value"),
        State("mk-resample", "value"),
        State("mk-alpha", "value"),
        State("mk-ignore-zeros", "value"),
        State("mk-te-window", "value"),
        State("mk-te-step", "value"),
        State("mk-te-overlap", "value"),
        prevent_initial_call=True,
    )
    def run_and_show(
        n_clicks,
        method,
        well,
        use_rolling,
        rolling_window,
        resample_freq,
        alpha,
        ignore_zeros,
        te_window,
        te_step,
        te_overlap,
    ):
        if not n_clicks:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            )

        empty_opts = [{"label": "All tables", "value": ALL_TABLES}]

        try:
            use_rolling_mean = (use_rolling or "yes") == "yes"
            try:
                window = (
                    int(rolling_window)
                    if rolling_window not in (None, "")
                    else DEFAULT_ROLLING_WINDOW
                )
            except (TypeError, ValueError):
                window = DEFAULT_ROLLING_WINDOW
            if window < 1:
                window = DEFAULT_ROLLING_WINDOW

            freq = resample_freq or DEFAULT_RESAMPLE
            try:
                alpha_val = (
                    float(alpha) if alpha not in (None, "") else DEFAULT_ALPHA
                )
            except (TypeError, ValueError):
                alpha_val = DEFAULT_ALPHA
            if not (0.0 < alpha_val < 1.0):
                alpha_val = DEFAULT_ALPHA

            try:
                te_win = (
                    int(te_window)
                    if te_window not in (None, "")
                    else DEFAULT_TE_WINDOW
                )
            except (TypeError, ValueError):
                te_win = DEFAULT_TE_WINDOW
            if te_win < 1:
                te_win = DEFAULT_TE_WINDOW

            try:
                te_stp = (
                    int(te_step) if te_step not in (None, "") else DEFAULT_TE_STEP
                )
            except (TypeError, ValueError):
                te_stp = DEFAULT_TE_STEP
            if te_stp < 1:
                te_stp = DEFAULT_TE_STEP

            te_ovlp = (te_overlap or ("yes" if DEFAULT_TE_OVERLAP else "no")) == "yes"
            ignore_z = (
                ignore_zeros or ("yes" if DEFAULT_IGNORE_ZEROS else "no")
            ) == "yes"

            frame = prepare_frame(data)
            tables, status = run_method(
                method,
                frame,
                well,
                well_columns,
                mapping_dict=mapping_dict,
                alpha=alpha_val,
                resample_freq=freq,
                use_rolling_mean=use_rolling_mean,
                rolling_window=window,
                ignore_zeros=ignore_z,
                te_window=te_win,
                te_step=te_stp,
                te_overlap=te_ovlp,
            )
            table_block = render_result_tables(tables)
            store_data = tables_to_store_payload(tables)
            options = export_table_options(tables)

            plot_well = (
                well_columns[0]
                if well in (None, ALL_WELLS) and well_columns
                else well
            )

            if plot_well and plot_well != ALL_WELLS and plot_well in frame.columns:
                raw = well_series(frame, plot_well)
                fit = sen_slope_fit(
                    raw,
                    resample_freq=freq,
                    use_rolling_mean=use_rolling_mean,
                    rolling_window=window,
                    ignore_zeros=ignore_z,
                )
                fig = create_level_figure(
                    raw,
                    plot_well,
                    show_rolling=use_rolling_mean,
                    rolling_window=window,
                    sen_fit=fit,
                )
            else:
                fig = empty_figure("Select a well to show the level plot.")

            status_el = html.Span(
                status,
                style={"color": COLORS["success"], "fontWeight": "bold"},
            )
            return (
                fig,
                table_block,
                status_el,
                store_data,
                _EXPORT_SHOWN,
                "",
                options,
                ALL_TABLES,
            )
        except Exception as exc:
            fig = empty_figure(str(exc))
            return (
                fig,
                html.Div(),
                html.Span(
                    str(exc), style={"color": COLORS["danger"], "fontWeight": "bold"}
                ),
                None,
                _EXPORT_HIDDEN,
                "",
                empty_opts,
                ALL_TABLES,
            )

    @app.callback(
        Output("mk-download-excel", "data"),
        Input("mk-save-excel", "n_clicks"),
        State("mk-results-store", "data"),
        State("mk-export-table", "value"),
        prevent_initial_call=True,
    )
    def save_excel(n_clicks, store_data, table_choice):
        if not n_clicks:
            return no_update
        frames = select_tables_for_export(
            store_payload_to_frames(store_data), table_choice
        )
        if not frames:
            return no_update
        content, filename = build_excel_bytes(frames)
        return dcc.send_bytes(content, filename)

    @app.callback(
        Output("mk-download-csv", "data"),
        Input("mk-save-csv", "n_clicks"),
        State("mk-results-store", "data"),
        State("mk-export-table", "value"),
        prevent_initial_call=True,
    )
    def save_csv(n_clicks, store_data, table_choice):
        if not n_clicks:
            return no_update
        frames = select_tables_for_export(
            store_payload_to_frames(store_data), table_choice
        )
        if not frames:
            return no_update
        content, filename = build_csv_bytes(frames)
        return dcc.send_bytes(content, filename)
