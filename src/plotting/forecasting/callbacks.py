"""
Callbacks for Groundwater Forecasting dashboard.
"""

import json

import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from .export_verification import verification_to_csv_bundle
from .constants import model_label
from .advanced import FIELD_KEYS, field_id
from .data_prep import slice_date_range
from .settings import settings_from_inputs
from .models import (
    compare_all_models,
    rolling_origin_backtest,
    run_forecast_evaluation,
)
from .plotting import (
    create_comparison_overlay_figure,
    create_comparison_table,
    create_coverage_table,
    create_forecast_figure,
    create_importance_table,
    create_lead_skill_figure,
    create_lead_skill_table,
    create_metrics_table,
    create_probabilistic_table,
    create_reliability_counts_table,
    create_reliability_figure,
    create_rolling_origin_table,
)


def _verification_block(result):
    """Probabilistic tables + reliability / lead-skill figures."""
    ver = result.get("verification") or {}
    lead = ver.get("lead_skill") or {}
    rel = ver.get("reliability") or {}

    children = [
        create_probabilistic_table(ver),
        create_lead_skill_table(lead),
        create_reliability_counts_table(rel),
        html.Div(
            [
                dcc.Graph(
                    figure=create_reliability_figure(rel),
                    style={"marginTop": "12px"},
                    config={"displayModeBar": True},
                ),
                dcc.Graph(
                    figure=create_lead_skill_figure(lead),
                    style={"marginTop": "12px"},
                    config={"displayModeBar": True},
                ),
            ]
        ),
    ]
    return html.Div(children)


def _result_extras(result):
    """Coverage + probabilistic verification + optional RF importance."""
    blocks = [
        create_metrics_table(
            result["metrics"],
            result["model"],
            result["horizon"],
            level_shifts=result.get("level_shifts") or [],
        ),
        create_coverage_table(
            result.get("coverage") or {}, result.get("interval_meta") or {}
        ),
        _verification_block(result),
    ]
    if result.get("feature_importance"):
        blocks.append(create_importance_table(result["feature_importance"]))
    return html.Div(blocks)


def _store_payload(result, fig_main):
    """JSON-serialisable verification + figure bundle for downloads."""
    ver = result.get("verification") or {}
    # Drop bulky ndarray fields before storing
    ver_store = {
        k: v
        for k, v in ver.items()
        if k
        not in {
            "per_lead_crps",
            "event_probabilities",
            "event_outcomes",
        }
    }
    # reliability / lead_skill may contain numpy arrays
    def _sanitize(obj):
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize(x) for x in obj]
        try:
            import numpy as np

            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
        except Exception:
            pass
        return obj

    lead_fig = create_lead_skill_figure(ver.get("lead_skill") or {})
    rel_fig = create_reliability_figure(ver.get("reliability") or {})
    return {
        "verification": _sanitize(ver_store),
        "figures": {
            "forecast": fig_main.to_plotly_json() if fig_main is not None else {},
            "reliability": rel_fig.to_plotly_json(),
            "lead_skill": lead_fig.to_plotly_json(),
        },
        "well": result.get("well"),
        "model": result.get("model"),
        "horizon": result.get("horizon"),
    }


def register_callbacks(app, full_data, well_columns):
    """Register forecasting callbacks."""

    @app.callback(
        [
            Output("forecast-plot", "figure"),
            Output("forecast-metrics", "children"),
            Output("forecast-status", "children"),
            Output("forecast-verification-store", "data"),
        ],
        Input("forecast-run-button", "n_clicks"),
        State("forecast-well", "value"),
        State("forecast-model", "value"),
        State("forecast-horizon", "value"),
        State("forecast-rain-column", "value"),
        State("forecast-date-range", "start_date"),
        State("forecast-date-range", "end_date"),
        *[State(field_id(key), "value") for key in FIELD_KEYS],
        prevent_initial_call=True,
    )
    def run_forecast(
        n_clicks,
        well,
        model_name,
        horizon,
        rain_column,
        start_date,
        end_date,
        *setting_values,
    ):
        if not n_clicks:
            return no_update, no_update, no_update, no_update

        try:
            horizon = int(horizon) if horizon not in (None, "") else 30
            if horizon < 1:
                raise ValueError("Horizon must be 1 day or more.")
            # Work on the chosen date range only (any start and end).
            data = slice_date_range(full_data, start_date, end_date)
            raw = dict(zip(FIELD_KEYS, setting_values))
            raw["rainfall_column"] = rain_column
            settings = settings_from_inputs(**raw)
            use_rainfall = bool(rain_column)
            if model_name in {"rolling_ar", "rolling_rf"}:
                base_model = {
                    "rolling_ar": "ar1",
                    "rolling_rf": "random_forest",
                }[model_name]
                backtest = rolling_origin_backtest(
                    data,
                    well=well,
                    model_name=base_model,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                    settings=settings,
                )
                result = run_forecast_evaluation(
                    data,
                    well=well,
                    model_name=base_model,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                    settings=settings,
                )
                fig = create_forecast_figure(result)
                metrics_block = html.Div(
                    [
                        create_rolling_origin_table(backtest),
                        html.Hr(),
                        _result_extras(
                            {
                                **result,
                                "model": f"{base_model} (latest hold-out)",
                            }
                        ),
                    ]
                )
                status = html.Span(
                    f"Done: {model_label(base_model)}, {horizon} days ahead, "
                    f"{backtest['summary']['n_folds']} repeated tests. "
                    "Results are in the tables below the plot.",
                    style={"color": "#27ae60", "fontWeight": "bold"},
                )
                return fig, metrics_block, status, _store_payload(result, fig)

            if model_name == "compare":
                comparison = compare_all_models(
                    data,
                    well=well,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                    settings=settings,
                )
                rows = comparison["rows"]

                def _rmse_key(row):
                    value = row["metrics"].get("RMSE")
                    try:
                        value = float(value)
                    except Exception:
                        return float("inf")
                    return value if value == value else float("inf")

                scored = [r for r in rows if r["metrics"].get("n")]
                best = (
                    model_label(sorted(scored, key=_rmse_key)[0]["model"])
                    if scored
                    else "—"
                )
                fig = create_comparison_overlay_figure(comparison)
                metrics_block = html.Div(
                    [
                        create_comparison_table(
                            rows,
                            level_shifts=comparison.get("level_shifts") or [],
                        ),
                        html.P(
                            "Click a model name in the legend to hide or show it. "
                            "Training is black; Validation (observed) is red.",
                            style={"color": "#7f8c8d", "marginTop": "8px"},
                        ),
                    ]
                )
                status = html.Span(
                    f"Done: compared all models on the validation window. "
                    f"Best by RMSE: {best}. Click the legend to show or hide models.",
                    style={"color": "#27ae60", "fontWeight": "bold"},
                )
                return fig, metrics_block, status, {
                    "verification": {},
                    "figures": {"forecast": fig.to_plotly_json()},
                    "well": well,
                    "model": "compare",
                    "horizon": horizon,
                }

            result = run_forecast_evaluation(
                data,
                well=well,
                model_name=model_name,
                horizon=horizon,
                use_rainfall=use_rainfall,
                settings=settings,
            )
            fig = create_forecast_figure(result)
            status = html.Span(
                f"Done: {model_label(model_name)}, {horizon} days ahead. "
                "Scores are in the tables below the plot.",
                style={"color": "#27ae60", "fontWeight": "bold"},
            )
            return fig, _result_extras(result), status, _store_payload(result, fig)
        except Exception as exc:
            fig = go.Figure()
            fig.update_layout(
                title="Forecast unavailable",
                template="plotly_white",
                height=420,
                annotations=[
                    dict(
                        text=str(exc),
                        xref="paper",
                        yref="paper",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(color="#c0392b", size=14),
                    )
                ],
            )
            status = html.Span(str(exc), style={"color": "#c0392b", "fontWeight": "bold"})
            return fig, html.Div(), status, None

    @app.callback(
        Output("forecast-download-csv", "data"),
        Input("forecast-export-csv-btn", "n_clicks"),
        State("forecast-verification-store", "data"),
        prevent_initial_call=True,
    )
    def export_csv(n_clicks, store):
        if not n_clicks or not store:
            return no_update
        bundle = verification_to_csv_bundle(store.get("verification") or {})
        # Combine into one multi-section text file for a single download
        parts = []
        for name, csv_text in bundle.items():
            parts.append(f"# {name}\n{csv_text.strip()}\n")
        content = "\n".join(parts)
        well = store.get("well", "well")
        model = store.get("model", "model")
        return dict(
            content=content,
            filename=f"forecast_verification_{well}_{model}.csv",
        )

    @app.callback(
        Output("forecast-download-fig", "data"),
        Input("forecast-export-fig-btn", "n_clicks"),
        State("forecast-verification-store", "data"),
        prevent_initial_call=True,
    )
    def export_figures(n_clicks, store):
        if not n_clicks or not store:
            return no_update
        payload = json.dumps(store.get("figures") or {}, indent=2)
        well = store.get("well", "well")
        model = store.get("model", "model")
        return dict(
            content=payload,
            filename=f"forecast_figures_{well}_{model}.json",
        )
