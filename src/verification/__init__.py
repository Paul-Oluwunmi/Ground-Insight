"""
Reusable forecast verification statistics (UI-agnostic).

Modules
-------
crps          — Continuous Ranked Probability Score (Gaussian + ensemble)
brier         — Brier score for threshold events
reliability   — reliability diagram binning (forecast prob vs observed frequency)
skill         — skill scores and lead-time error aggregation
ensemble      — residual ensembles from point forecasts + rolling residuals
"""

from .brier import brier_score, event_outcomes, event_probabilities_ensemble
from .crps import crps_ensemble, crps_gaussian, mean_crps_ensemble
from .ensemble import residual_ensemble
from .reliability import reliability_curve
from .skill import lead_time_rmse, skill_score

__all__ = [
    "crps_gaussian",
    "crps_ensemble",
    "mean_crps_ensemble",
    "brier_score",
    "event_outcomes",
    "event_probabilities_ensemble",
    "reliability_curve",
    "skill_score",
    "lead_time_rmse",
    "residual_ensemble",
]
