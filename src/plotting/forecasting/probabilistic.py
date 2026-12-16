"""
Probabilistic verification wired to rolling-origin residual ensembles.

Uses the shared ``src.verification`` package. Ensembles are formed as
point_forecast + residuals from *earlier* folds only (no future leakage).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.verification import (
    brier_score,
    event_outcomes,
    event_probabilities_ensemble,
    mean_crps_ensemble,
    reliability_curve,
    residual_ensemble,
)
from src.verification.crps import crps_gaussian
from src.verification.ensemble import ensemble_sigma
from src.verification.skill import lead_skill_table, lead_time_rmse

from .baselines import forecast_persistence, forecast_seasonal_naive
from .constants import (
    DROUGHT_EVENT_QUANTILE,
    RELIABILITY_N_BINS,
    ROLLING_MIN_HISTORY_BEFORE_ORIGIN,
    VERIFICATION_MIN_ENSEMBLE,
)
from .data_prep import (
    lead_forecast,
    lead_observed,
    prepare_daily_series,
    time_holdout_split,
)
from .intervals import collect_lead_residuals
from .registry import MODEL_FUNCS
from .settings import ForecastSettings, resolve


def drought_threshold_from_train(
    train_levels,
    quantile: float = DROUGHT_EVENT_QUANTILE,
) -> float:
    """
    Threshold for a "low-water" event: the ``quantile`` of the training levels.

    This is the threshold-level method used in groundwater-drought studies, here
    with one fixed percentile for the whole record (published studies often use a
    threshold that varies by calendar month). Readings are water LEVELS, so low
    water is below the threshold.
    """
    vals = np.asarray(train_levels, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0 or not np.isfinite(quantile):
        return float("nan")
    return float(np.quantile(vals, quantile))


def verify_holdout_ensemble(
    y_true,
    y_pred,
    resid_prior: np.ndarray,
    *,
    threshold: float,
    fair_crps: bool = True,
    n_bins: int = RELIABILITY_N_BINS,
) -> Dict:
    """
    CRPS / Brier / reliability for one hold-out window using a residual ensemble.

    resid_prior must exclude the fold being scored.
    """
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    horizon = min(yt.size, yp.size)
    yt, yp = yt[:horizon], yp[:horizon]

    ens = residual_ensemble(yp, resid_prior)
    result: Dict = {
        "CRPS": float("nan"),
        "CRPS_gaussian": float("nan"),
        "Brier": float("nan"),
        "threshold": float(threshold) if np.isfinite(threshold) else float("nan"),
        "n_crps": 0,
        "n_brier": 0,
        "n_members": int(ens.shape[0]),
        "reliability": reliability_curve([], [], n_bins=n_bins),
        "method": "residual_ensemble",
        "ok": False,
    }

    if ens.shape[0] < VERIFICATION_MIN_ENSEMBLE:
        # Gaussian fallback from residual std if possible
        sigma = ensemble_sigma(resid_prior, horizon)
        g = crps_gaussian(yt, yp, sigma)
        g = np.atleast_1d(np.asarray(g, dtype=float))
        ok = np.isfinite(g)
        if np.any(ok):
            result["CRPS_gaussian"] = float(np.mean(g[ok]))
            result["n_crps"] = int(ok.sum())
            result["method"] = "gaussian_residual_sigma"
            result["ok"] = True
        return result

    crps_summary = mean_crps_ensemble(yt, ens, fair=fair_crps)
    result["CRPS"] = crps_summary["CRPS"]
    result["n_crps"] = crps_summary["n"]
    result["per_lead_crps"] = crps_summary.get("per_lead")

    # Gaussian companion (same residual sigma)
    sigma = ensemble_sigma(resid_prior, horizon)
    g = crps_gaussian(yt, yp, sigma)
    g = np.atleast_1d(np.asarray(g, dtype=float))
    g_ok = np.isfinite(g)
    if np.any(g_ok):
        result["CRPS_gaussian"] = float(np.mean(g[g_ok]))

    if np.isfinite(threshold):
        probs = event_probabilities_ensemble(ens, threshold, below=True)
        probs = np.atleast_1d(np.asarray(probs, dtype=float))
        outcomes = event_outcomes(yt, threshold, below=True)
        bs = brier_score(probs, outcomes)
        result["Brier"] = bs["Brier"]
        result["n_brier"] = bs["n"]
        result["event_probabilities"] = probs
        result["event_outcomes"] = outcomes
        result["reliability"] = reliability_curve(probs, outcomes, n_bins=n_bins)

    result["ok"] = np.isfinite(result["CRPS"]) or np.isfinite(result["Brier"])
    return result


def collect_model_error_matrix(
    data,
    well: str,
    model_name: str,
    horizon: int,
    n_origins: Optional[int] = None,
    step: Optional[int] = None,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    (obs − pred) matrix for a model across rolling origins — same geometry
    as ``collect_lead_residuals``.
    """
    if model_name in MODEL_FUNCS:
        return collect_lead_residuals(
            data,
            well=well,
            model_name=model_name,
            horizon=horizon,
            n_origins=n_origins,
            step=step,
            use_rainfall=use_rainfall,
            settings=settings,
        )

    # Baseline callables not always in MODEL_FUNCS with rain kwargs — handled below
    s = resolve(settings)
    n_origins = s.n_origins if n_origins is None else n_origins
    step = step if step is not None else s.step_for(horizon)
    daily = prepare_daily_series(data, well, s.rainfall_column)
    n_origins_eff = n_origins
    min_needed = horizon + step * n_origins + ROLLING_MIN_HISTORY_BEFORE_ORIGIN
    if len(daily) < min_needed:
        n_origins_eff = max(
            2,
            (len(daily) - horizon - ROLLING_MIN_HISTORY_BEFORE_ORIGIN) // max(step, 1),
        )

    rows: List[np.ndarray] = []
    origins: List[str] = []
    for i in range(n_origins_eff):
        end = len(daily) - i * step
        if end - horizon <= ROLLING_MIN_HISTORY_BEFORE_ORIGIN:
            break
        subset = daily.iloc[:end]
        try:
            train, test = time_holdout_split(subset, horizon)
            if model_name == "persistence":
                pred = forecast_persistence(train, horizon)
            elif model_name == "seasonal_naive":
                pred = forecast_seasonal_naive(train, horizon, settings=s)
            else:
                pred = MODEL_FUNCS[model_name](
                    train, horizon, use_rainfall=use_rainfall, settings=s
                )
            rows.append(
                lead_observed(train, test, horizon)
                - lead_forecast(train, pred, horizon)
            )
            origins.append(str(train.index[-1].date()))
        except Exception:
            continue

    if len(rows) < 1:
        return np.empty((0, horizon)), []
    return np.vstack(rows), origins


def lead_time_skill_vs_baselines(
    data,
    well: str,
    model_name: str,
    horizon: int,
    n_origins: Optional[int] = None,
    step: Optional[int] = None,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> Dict:
    """
    Per-lead RMSE and skill vs persistence and seasonal-naive.

    All three models are evaluated on the same rolling-origin folds.
    """
    s = resolve(settings)
    n_origins = s.n_origins if n_origins is None else n_origins
    step = step if step is not None else s.step_for(horizon)
    err_model, origins = collect_model_error_matrix(
        data, well, model_name, horizon, n_origins, step, use_rainfall, s
    )
    err_pers, _ = collect_model_error_matrix(
        data, well, "persistence", horizon, n_origins, step, use_rainfall, s
    )
    err_seas, _ = collect_model_error_matrix(
        data, well, "seasonal_naive", horizon, n_origins, step, use_rainfall, s
    )

    # Align fold counts (take the minimum shared rows from the front — most recent)
    n = min(err_model.shape[0], err_pers.shape[0], err_seas.shape[0])
    if n == 0:
        return lead_skill_table(
            np.full(horizon, np.nan),
            np.full(horizon, np.nan),
            np.full(horizon, np.nan),
        ) | {"n_folds": 0, "origins": []}

    table = lead_skill_table(
        lead_time_rmse(err_model[:n]),
        lead_time_rmse(err_pers[:n]),
        lead_time_rmse(err_seas[:n]),
    )
    table["n_folds"] = n
    table["origins"] = origins[:n]
    return table


def aggregated_reliability_from_folds(
    data,
    well: str,
    model_name: str,
    horizon: int,
    threshold: float,
    n_origins: Optional[int] = None,
    step: Optional[int] = None,
    use_rainfall: bool = True,
    n_bins: int = RELIABILITY_N_BINS,
    settings: ForecastSettings = None,
) -> Dict:
    """
    Pool (probability, outcome) pairs across rolling folds.

    For fold i (0 = most recent), the ensemble uses residuals from folds i+1…
    so verification never sees the fold being scored.
    """
    resid_all, _ = collect_lead_residuals(
        data,
        well=well,
        model_name=model_name,
        horizon=horizon,
        n_origins=n_origins,
        step=step,
        use_rainfall=use_rainfall,
        settings=settings,
    )
    if resid_all.shape[0] < 2 or not np.isfinite(threshold):
        return reliability_curve([], [], n_bins=n_bins)

    s = resolve(settings)
    daily = prepare_daily_series(data, well, s.rainfall_column)
    step = step if step is not None else s.step_for(horizon)
    all_p: List[float] = []
    all_o: List[float] = []

    for i in range(resid_all.shape[0] - 1):
        end = len(daily) - i * step
        if end - horizon <= ROLLING_MIN_HISTORY_BEFORE_ORIGIN:
            break
        subset = daily.iloc[:end]
        try:
            train, test = time_holdout_split(subset, horizon)
            pred = MODEL_FUNCS[model_name](
                train, horizon, use_rainfall=use_rainfall, settings=s
            )
            yt = lead_observed(train, test, horizon)
            yp = lead_forecast(train, pred, horizon)
            resid_prior = resid_all[i + 1 :, :]
            ens = residual_ensemble(yp, resid_prior)
            if ens.shape[0] < VERIFICATION_MIN_ENSEMBLE:
                continue
            probs = np.atleast_1d(
                np.asarray(
                    event_probabilities_ensemble(ens, threshold, below=True),
                    dtype=float,
                )
            )
            outcomes = event_outcomes(yt, threshold, below=True)
            n = min(len(probs), len(outcomes), len(yt))
            for t in range(n):
                if np.isfinite(probs[t]) and np.isfinite(outcomes[t]):
                    all_p.append(float(probs[t]))
                    all_o.append(float(outcomes[t]))
        except Exception:
            continue

    return reliability_curve(all_p, all_o, n_bins=n_bins)


def verification_export_rows(verification: Dict) -> Dict[str, List[Dict]]:
    """Flatten verification payload into CSV-friendly row lists."""
    from src.verification.reliability import reliability_rows

    summary = [
        {
            "CRPS": verification.get("CRPS"),
            "CRPS_gaussian": verification.get("CRPS_gaussian"),
            "Brier": verification.get("Brier"),
            "threshold": verification.get("threshold"),
            "n_crps": verification.get("n_crps"),
            "n_brier": verification.get("n_brier"),
            "n_members": verification.get("n_members"),
            "method": verification.get("method"),
        }
    ]
    skill = verification.get("lead_skill") or {}
    skill_rows = []
    leads = skill.get("lead", [])
    for i, lead in enumerate(np.atleast_1d(leads)):
        skill_rows.append(
            {
                "lead": int(lead),
                "rmse_model": _finite_or_none(skill["rmse_model"], i),
                "rmse_persistence": _finite_or_none(skill["rmse_persistence"], i),
                "rmse_seasonal_naive": _finite_or_none(
                    skill["rmse_seasonal_naive"], i
                ),
                "skill_vs_persistence": _finite_or_none(
                    skill["skill_vs_persistence"], i
                ),
                "skill_vs_seasonal_naive": _finite_or_none(
                    skill["skill_vs_seasonal_naive"], i
                ),
            }
        )
    rel = verification.get("reliability") or {}
    return {
        "summary": summary,
        "lead_skill": skill_rows,
        "reliability": reliability_rows(rel),
    }


def _finite_or_none(arr, i):
    a = np.asarray(arr, dtype=float)
    if i >= a.size:
        return None
    v = float(a[i])
    return v if np.isfinite(v) else None
