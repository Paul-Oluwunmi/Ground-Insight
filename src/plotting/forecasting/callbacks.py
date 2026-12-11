"""
Callbacks for Groundwater Forecasting dashboard.
"""

import json

import plotly.graph_objects as go
from dash import Input, Output, State, dcc, html, no_update

from .export_verification import verification_to_csv_bundle
from .models import (
    compare_all_models,
    rolling_origin_backtest,
    run_forecast_evaluation,
)
from .plotting import (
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
        create_metrics_table(result["metrics"], result["model"], result["horizon"]),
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


def register_callbacks(app, data, well_columns):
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
        State("forecast-use-rain", "value"),
        State("forecast-show-seasons", "value"),
        prevent_initial_call=True,
    )
    def run_forecast(n_clicks, well, model_name, horizon, use_rain, show_seasons):
        if not n_clicks:
            return no_update, no_update, no_update, no_update

        horizon = int(horizon or 30)
        use_rainfall = use_rain == "yes"
        show_season_flag = show_seasons == "yes"

        try:
            if model_name in {"rolling_ar", "rolling_rf", "rolling_gbm"}:
                base_model = {
                    "rolling_ar": "ar_ridge",
                    "rolling_rf": "random_forest",
                    "rolling_gbm": "gradient_boosting",
                }[model_name]
                backtest = rolling_origin_backtest(
                    data,
                    well=well,
                    model_name=base_model,
                    horizon=horizon,
                    n_origins=5,
                    step=max(7, horizon // 2),
                    use_rainfall=use_rainfall,
                )
                result = run_forecast_evaluation(
                    data,
                    well=well,
                    model_name=base_model,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                )
                fig = create_forecast_figure(result, show_seasons=show_season_flag)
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
                s = backtest["summary"]
                cov = result.get("coverage", {}).get("coverage")
                cov_txt = f", coverage={cov:.0%}" if cov == cov else ""
                ver = result.get("verification") or {}
                crps = ver.get("CRPS")
                crps_txt = f", CRPS={crps:.4f}" if crps == crps else ""
                status = html.Span(
                    (
                        f"Rolling-origin ({s['n_folds']} folds) mean "
                        f"RMSE={s['RMSE']:.4f}, NSE={s['NSE']:.3f}{cov_txt}{crps_txt}"
                    ),
                    style={"color": "#27ae60", "fontWeight": "bold"},
                )
                return fig, metrics_block, status, _store_payload(result, fig)

            if model_name == "compare":
                rows = compare_all_models(
                    data,
                    well=well,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                )

                def _rmse_key(row):
                    value = row["metrics"].get("RMSE")
                    try:
                        value = float(value)
                    except Exception:
                        return 1e9
                    return value if value == value else 1e9

                best = sorted(rows, key=_rmse_key)[0]["model"]
                result = run_forecast_evaluation(
                    data,
                    well=well,
                    model_name=best,
                    horizon=horizon,
                    use_rainfall=use_rainfall,
                )
                fig = create_forecast_figure(result, show_seasons=show_season_flag)
                metrics_block = html.Div(
                    [
                        create_comparison_table(rows),
                        html.Hr(),
                        _result_extras(
                            {**result, "model": f"{best} (best by RMSE)"}
                        ),
                    ]
                )
                status = html.Span(
                    f"Compared all models. Best by RMSE: {best}",
                    style={"color": "#27ae60", "fontWeight": "bold"},
                )
                return fig, metrics_block, status, _store_payload(result, fig)

            result = run_forecast_evaluation(
                data,
                well=well,
                model_name=model_name,
                horizon=horizon,
                use_rainfall=use_rainfall,
            )
            fig = create_forecast_figure(result, show_seasons=show_season_flag)
            m = result["metrics"]
            cov = result.get("coverage", {}).get("coverage")
            cov_txt = f", coverage={cov:.0%}" if cov == cov else ""
            ver = result.get("verification") or {}
            crps = ver.get("CRPS")
            crps_txt = f", CRPS={crps:.4f}" if crps == crps else ""
            status = html.Span(
                (
                    f"Hold-out MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}, "
                    f"NSE={m['NSE']:.3f}, KGE={m['KGE']:.3f}{cov_txt}{crps_txt}"
                ),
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
