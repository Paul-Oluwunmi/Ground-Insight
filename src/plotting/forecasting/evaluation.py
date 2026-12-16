"""
Hold-out evaluation, lead-time intervals, rolling-origin, and model comparison.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .constants import ROLLING_MIN_HISTORY_BEFORE_ORIGIN
from .data_prep import (
    lead_forecast,
    lead_observed,
    prepare_daily_series,
    time_holdout_split,
)
from .intervals import (
    collect_lead_residuals,
    empirical_coverage,
    lead_time_intervals,
    residual_offsets_from_matrix,
)
from .level_shift import detect_level_shifts
from .metrics import evaluate_forecast
from .probabilistic import (
    aggregated_reliability_from_folds,
    drought_threshold_from_train,
    lead_time_skill_vs_baselines,
    verify_holdout_ensemble,
)
from .registry import MODEL_FUNCS
from .settings import ForecastSettings, resolve


def _persistence(train, test) -> np.ndarray:
    """Persistence forecast (last measured level) for each hold-out row."""
    return np.full(len(test), float(train["level"].iloc[-1]))


def run_forecast_evaluation(
    data,
    well: str,
    model_name: str = "ar1",
    horizon: int = 30,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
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

    s = resolve(settings)
    daily = prepare_daily_series(data, well, s.rainfall_column)
    train, test = time_holdout_split(daily, horizon)

    pred_full = MODEL_FUNCS[model_name](
        train, horizon, use_rainfall=use_rainfall, settings=s
    )
    pred_test = pred_full.reindex(test.index)
    metrics = evaluate_forecast(
        test["level"].values,
        pred_test.values,
        _persistence(train, test),
        float(train["level"].mean()),
    )
    # Lead-aligned arrays (index k = k+1 days after the origin, NaN = not observed)
    yt_lead = lead_observed(train, test, horizon)
    yp_lead = lead_forecast(train, pred_full, horizon)

    forward = MODEL_FUNCS[model_name](
        daily, horizon, use_rainfall=use_rainfall, settings=s
    )

    step = s.step_for(horizon)
    # Lead-time residuals from rolling origins (includes recent folds).
    resid_all, origins = collect_lead_residuals(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        n_origins=s.n_origins,
        step=step,
        use_rainfall=use_rainfall,
        settings=s,
    )
    lower, upper, interval_meta = lead_time_intervals(
        resid_all, forward, lower_q=s.lower_q, upper_q=s.upper_q
    )

    # Coverage on latest hold-out using offsets from earlier folds only.
    coverage = {
        "coverage": float("nan"),
        "n": 0,
        "nominal": interval_meta.get("nominal_coverage", float("nan")),
    }
    resid_prior = np.empty((0, horizon))
    if resid_all.shape[0] >= 2:
        resid_prior = resid_all[1:, :]  # drop most-recent origin row
        lo_off, hi_off = residual_offsets_from_matrix(
            resid_prior, horizon, s.lower_q, s.upper_q
        )
        coverage = empirical_coverage(
            yt_lead, yp_lead, lo_off, hi_off, nominal=s.upper_q - s.lower_q
        )
        interval_meta["coverage_fold_origin"] = origins[0] if origins else None
        interval_meta["coverage_n_prior_folds"] = int(resid_prior.shape[0])

    interval_meta["empirical_coverage"] = coverage.get("coverage")
    interval_meta["coverage_n"] = coverage.get("n")

    # --- Advanced probabilistic verification (does not alter point metrics) ---
    threshold = drought_threshold_from_train(
        train["level"].values, s.event_quantile
    )
    verification = verify_holdout_ensemble(
        yt_lead,
        yp_lead,
        resid_prior,
        threshold=threshold,
    )
    verification["threshold_quantile"] = s.event_quantile
    verification["lead_skill"] = lead_time_skill_vs_baselines(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        n_origins=s.n_origins,
        step=step,
        use_rainfall=use_rainfall,
        settings=s,
    )
    # Pool more (p, o) pairs across folds for a stabler reliability diagram
    verification["reliability"] = aggregated_reliability_from_folds(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        threshold=threshold,
        n_origins=s.n_origins,
        step=step,
        use_rainfall=use_rainfall,
        settings=s,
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
        "level_shifts": detect_level_shifts(daily, s),
        "settings": s,
    }


def rolling_origin_backtest(
    data,
    well: str,
    model_name: str = "ar1",
    horizon: int = 30,
    n_origins: Optional[int] = None,
    step: Optional[int] = None,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> Dict:
    """
    Repeat time-ordered hold-outs at several origins walking backward by `step`.

    Requires enough history so each origin still has
    ``ROLLING_MIN_HISTORY_BEFORE_ORIGIN`` days before the hold-out window.
    """
    if model_name not in MODEL_FUNCS:
        raise ValueError(f"Unknown model '{model_name}'")

    s = resolve(settings)
    n_origins = s.n_origins if n_origins is None else n_origins
    step = step if step is not None else s.step_for(horizon)
    daily = prepare_daily_series(data, well, s.rainfall_column)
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
            train, horizon, use_rainfall=use_rainfall, settings=s
        ).reindex(test.index)
        metrics = evaluate_forecast(
            test["level"].values,
            pred.values,
            _persistence(train, test),
            float(train["level"].mean()),
        )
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
        "PI": _mean_metric("PI"),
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
    settings: ForecastSettings = None,
) -> Dict:
    """
    Evaluate every registered model on the same validation window.

    Fits each model once on the training split and scores it on the held-out
    days. Returns point metrics plus the series needed for an overlay plot.
    Rolling residual / CRPS work is skipped here so the comparison stays fast.
    """
    s = resolve(settings)
    daily = prepare_daily_series(data, well, s.rainfall_column)
    train, test = time_holdout_split(daily, horizon)
    y_base = _persistence(train, test)
    train_mean = float(train["level"].mean())
    rows: List[Dict] = []
    forecasts: Dict[str, object] = {}
    for name, func in MODEL_FUNCS.items():
        try:
            pred_full = func(train, horizon, use_rainfall=use_rainfall, settings=s)
            pred = pred_full.reindex(test.index)
            metrics = evaluate_forecast(
                test["level"].to_numpy(dtype=float),
                pred.to_numpy(dtype=float),
                y_base,
                train_mean,
            )
            forecasts[name] = pred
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
                        "n": 0,
                        "error": str(exc),
                    },
                }
            )
    return {
        "well": well,
        "horizon": int(horizon),
        "settings": s,
        "daily": daily,
        "train": train,
        "test": test,
        "forecasts": forecasts,
        "rows": rows,
        "level_shifts": detect_level_shifts(daily, s),
    }
