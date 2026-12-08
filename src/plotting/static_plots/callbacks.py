"""Callbacks: dual-panel plot + summary statistics table underneath."""

from __future__ import annotations

import pandas as pd
from dash import Input, Output, html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY

from .cache import cache_well_data, get_cached_well_data
from .data_processing import (
    calculate_all_intervals_for_series,
    get_series_for_interval,
    own_series_counts,
    preprocess_data_for_speed,
    series_plot_specs,
)
from .plotting import build_dual_panel_figure
from .stats_features import compute_series_stats
from .tables import create_stats_table


def register_callbacks(app, data, well_columns):
    data = preprocess_data_for_speed(data)
    specs = {s["column"]: s for s in series_plot_specs(data, well_columns)}
    data_hash = str(hash(str(data.shape) + str(list(data.columns))))

    def _intervals_for(spec):
        column = spec["column"]
        cache_key = f"{column}:{spec['how']}"
        cached = get_cached_well_data(data_hash, cache_key)
        if cached is not None:
            return cached
        intervals = calculate_all_intervals_for_series(
            data,
            column,
            how=spec["how"],
            interval_names=spec["intervals"],
        )
        if intervals:
            cache_well_data(data_hash, cache_key, intervals)
        return intervals or {}

    @app.callback(
        Output("static-plot", "figure"),
        Output("static-stats-table", "children"),
        Input("static-series", "value"),
    )
    def update_plot_and_stats(series_name):
        if not series_name or series_name not in specs:
            from plotly.subplots import make_subplots

            empty = make_subplots(rows=2, cols=1)
            msg = html.Div(
                "Select a well.",
                style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
            )
            return empty, msg

        spec = specs[series_name]
        intervals = _intervals_for(spec)
        fig = build_dual_panel_figure(spec, intervals)

        try:
            _xp, _yp, x_stats, y_stats = get_series_for_interval(
                data,
                series_name,
                "original",
                how=spec["how"],
            )
            # Counts from this well/rainfall record only (ignore outer-merge blanks)
            _n_valid, n_nan = own_series_counts(data, series_name)
            rows = compute_series_stats(
                y_stats,
                times=x_stats,
                interval_label="Original Data",
                series_label=spec["label"],
                n_nan=n_nan,
            )
            table = create_stats_table(rows)
        except Exception as exc:
            table = html.Div(
                str(exc),
                style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
            )
        return fig, table
