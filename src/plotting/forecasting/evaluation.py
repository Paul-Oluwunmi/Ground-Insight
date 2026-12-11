"""
Hold-out evaluation, lead-time intervals, rolling-origin, and model comparison.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .constants import DROUGHT_EVENT_QUANTILE, ROLLING_MIN_HISTORY_BEFORE_ORIGIN
from .data_prep import prepare_daily_series, time_holdout_split
from .intervals import (
    collect_lead_residuals,
    empirical_coverage,
    lead_time_intervals,
    residual_offsets_from_matrix,
)
from .metrics import evaluate_forecast
from .probabilistic import (
    aggregated_reliability_from_folds,
    drought_threshold_from_train,
    lead_time_skill_vs_baselines,
    verify_holdout_ensemble,
)
from .registry import MODEL_FUNCS


def run_forecast_evaluation(
    data,
    well: str,
    model_name: str = "ar_ridge",
    horizon: int = 30,
    use_rainfall: bool = True,
) -> Dict:
    """
    Fit on all but last `horizon` days, score against hold-out, then refit on
    the full series for a forward forecast of the same horizon.

    Prediction intervals use lead-time residual quantiles from rolling-origin
    folds (earlier origins). Empirical coverage is measured on the latest
    hold-out using offsets fitted without that fold.

    Probabilistic scores (CRPS, Brier, reliability) use a residual ensemble
    built from earlier folds only. Lead-time skill compares the model to
    persistence and seasonal-naive baselines on the same rolling origins.
    """
    if model_name not in MODEL_FUNCS:
        raise ValueError(f"Unknown model '{model_name}'")

    daily = prepare_daily_series(data, well)
    train, test = time_holdout_split(daily, horizon)

    pred_test = MODEL_FUNCS[model_name](
        train, horizon, use_rainfall=use_rainfall
    ).reindex(test.index)
    metrics = evaluate_forecast(test["level"].values, pred_test.values)

    forward = MODEL_FUNCS[model_name](
        daily, horizon, use_rainfall=use_rainfall
    )

    step = max(7, horizon // 2)
    # Lead-time residuals from rolling origins (includes recent folds).
    resid_all, origins = collect_lead_residuals(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        n_origins=8,
        step=step,
        use_rainfall=use_rainfall,
    )
    lower, upper, interval_meta = lead_time_intervals(resid_all, forward)

    # Coverage on latest hold-out using offsets from earlier folds only.
    coverage = {
        "coverage": float("nan"),
        "n": 0,
        "nominal": interval_meta.get("nominal_coverage", float("nan")),
    }
    resid_prior = np.empty((0, horizon))
    if resid_all.shape[0] >= 2:
        resid_prior = resid_all[1:, :]  # drop most-recent origin row
        lo_off, hi_off = residual_offsets_from_matrix(resid_prior, horizon)
        coverage = empirical_coverage(
            test["level"].values, pred_test.values, lo_off, hi_off
        )
        interval_meta["coverage_fold_origin"] = origins[0] if origins else None
        interval_meta["coverage_n_prior_folds"] = int(resid_prior.shape[0])

    interval_meta["empirical_coverage"] = coverage.get("coverage")
    interval_meta["coverage_n"] = coverage.get("n")

    # --- Advanced probabilistic verification (does not alter point metrics) ---
    threshold = drought_threshold_from_train(
        train["level"].values, DROUGHT_EVENT_QUANTILE
    )
    verification = verify_holdout_ensemble(
        test["level"].values,
        pred_test.values,
        resid_prior,
        threshold=threshold,
    )
    verification["threshold_quantile"] = DROUGHT_EVENT_QUANTILE
    verification["lead_skill"] = lead_time_skill_vs_baselines(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        n_origins=8,
        step=step,
        use_rainfall=use_rainfall,
    )
    # Pool more (p, o) pairs across folds for a stabler reliability diagram
    verification["reliability"] = aggregated_reliability_from_folds(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        threshold=threshold,
        n_origins=8,
        step=step,
        use_rainfall=use_rainfall,
    )

    feature_importance = getattr(forward, "attrs", {}).get("feature_importance")

    return {
        "well": well,
        "model": model_name,
        "horizon": horizon,
        "daily": daily,
        "train": train,
        "test": test,
        "pred_test": pred_test,
        "forward": forward,
        "forward_lower": lower,
        "forward_upper": upper,
        "interval_meta": interval_meta,
        "coverage": coverage,
        "feature_importance": feature_importance,
        "metrics": metrics,
        "verification": verification,
    }


def rolling_origin_backtest(
    data,
    well: str,
    model_name: str = "ar_ridge",
    horizon: int = 14,
    n_origins: int = 5,
    step: int = 14,
    use_rainfall: bool = True,
) -> Dict:
    """
    Repeat time-ordered hold-outs at several origins walking backward by `step`.

    Requires enough history so each origin still has
    ROLLING_MIN_HISTORY_BEFORE_ORIGIN days before the hold-out window.
    """
    if model_name not in MODEL_FUNCS:
        raise ValueError(f"Unknown model '{model_name}'")

    daily = prepare_daily_series(data, well)
    min_needed = horizon + step * n_origins + ROLLING_MIN_HISTORY_BEFORE_ORIGIN
    if len(daily) < min_needed:
        raise ValueError(
            "Series too short for rolling-origin backtest with the chosen settings "
            f"(need ≥ {min_needed} daily points, got {len(daily)})"
        )

    fold_metrics: List[Dict] = []
    for i in range(n_origins):
        end = len(daily) - i * step
        if end - horizon <= ROLLING_MIN_HISTORY_BEFORE_ORIGIN:
            break
        subset = daily.iloc[:end]
        train, test = time_holdout_split(subset, horizon)
        pred = MODEL_FUNCS[model_name](
            train, horizon, use_rainfall=use_rainfall
        ).reindex(test.index)
        metrics = evaluate_forecast(test["level"].values, pred.values)
        metrics["origin"] = str(train.index[-1].date())
        fold_metrics.append(metrics)

    if not fold_metrics:
        raise ValueError("Could not build any rolling-origin folds")

    def _mean_metric(key: str) -> float:
        vals = [m[key] for m in fold_metrics if np.isfinite(m.get(key, np.nan))]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "MAE": _mean_metric("MAE"),
        "RMSE": _mean_metric("RMSE"),
        "Bias": _mean_metric("Bias"),
        "NSE": _mean_metric("NSE"),
        "KGE": _mean_metric("KGE"),
        "n_folds": len(fold_metrics),
    }
    return {
        "well": well,
        "model": model_name,
        "horizon": horizon,
        "folds": fold_metrics,
        "summary": summary,
    }


def compare_all_models(
    data,
    well: str,
    horizon: int = 30,
    use_rainfall: bool = True,
) -> List[Dict]:
    """
    Evaluate every registered model on the same hold-out window.

    Point metrics (MAE/RMSE/…) are unchanged. When residual folds are
    available, each row also includes hold-out CRPS and Brier.
    """
    daily = prepare_daily_series(data, well)
    train, test = time_holdout_split(daily, horizon)
    threshold = drought_threshold_from_train(
        train["level"].values, DROUGHT_EVENT_QUANTILE
    )
    step = max(7, horizon // 2)
    rows: List[Dict] = []
    for name, func in MODEL_FUNCS.items():
        try:
            pred = func(train, horizon, use_rainfall=use_rainfall).reindex(test.index)
            metrics = evaluate_forecast(test["level"].values, pred.values)
            # Probabilistic extras (best-effort; never breaks comparison)
            try:
                resid_all, _ = collect_lead_residuals(
                    data,
                    well=well,
                    model_name=name,
                    horizon=horizon,
                    n_origins=8,
                    step=step,
                    use_rainfall=use_rainfall,
                )
                resid_prior = (
                    resid_all[1:, :] if resid_all.shape[0] >= 2 else np.empty((0, horizon))
                )
                ver = verify_holdout_ensemble(
                    test["level"].values,
                    pred.values,
                    resid_prior,
                    threshold=threshold,
                )
                metrics["CRPS"] = ver.get("CRPS")
                metrics["Brier"] = ver.get("Brier")
            except Exception:
                metrics["CRPS"] = float("nan")
                metrics["Brier"] = float("nan")
            rows.append({"model": name, "metrics": metrics})
        except Exception as exc:
            rows.append(
                {
                    "model": name,
                    "metrics": {
                        "MAE": float("nan"),
                        "RMSE": float("nan"),
                        "Bias": float("nan"),
                        "NSE": float("nan"),
                        "KGE": float("nan"),
                        "CRPS": float("nan"),
                        "Brier": float("nan"),
                        "n": 0,
                        "error": str(exc),
                    },
                }
            )
    return rows
