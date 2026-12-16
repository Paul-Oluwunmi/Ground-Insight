"""
Simple feature-selection helpers for groundwater / rainfall predictors.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats

from .regression import ols_regression


def rank_by_correlation(
    matrix: np.ndarray,
    columns: Sequence[str],
    target: str,
    *,
    method: str = "pearson",
) -> Dict:
    """
    Rank predictors by |correlation| with the target (complete cases per pair).
    """
    names = list(columns)
    if target not in names:
        return {"ok": False, "message": f"Target '{target}' not in columns.", "ranks": []}

    X = np.asarray(matrix, dtype=float)
    t_idx = names.index(target)
    y = X[:, t_idx]
    ranks: List[Dict] = []

    for i, name in enumerate(names):
        if name == target:
            continue
        xi = X[:, i]
        mask = np.isfinite(y) & np.isfinite(xi)
        n = int(mask.sum())
        if n < 3 or np.std(y[mask]) == 0 or np.std(xi[mask]) == 0:
            ranks.append(
                {
                    "feature": name,
                    "correlation": float("nan"),
                    "abs_correlation": float("nan"),
                    "p_value": float("nan"),
                    "n": n,
                }
            )
            continue
        if method == "spearman":
            r, pv = stats.spearmanr(xi[mask], y[mask])
        else:
            r, pv = stats.pearsonr(xi[mask], y[mask])
        ranks.append(
            {
                "feature": name,
                "correlation": float(r),
                "abs_correlation": float(abs(r)),
                "p_value": float(pv),
                "n": n,
            }
        )

    ranks.sort(
        key=lambda row: (
            -row["abs_correlation"]
            if row["abs_correlation"] == row["abs_correlation"]
            else float("inf")
        )
    )
    return {"ok": True, "message": "", "target": target, "method": method, "ranks": ranks}


def stepwise_r2_forward(
    matrix: np.ndarray,
    columns: Sequence[str],
    target: str,
    *,
    max_features: int | None = None,
    min_r2_gain: float = 0.01,
) -> Dict:
    """
    Greedy forward selection: add the predictor that most increases adj-R².

    Stops when gain < min_r2_gain or max_features reached.
    """
    names = list(columns)
    if target not in names:
        return {"ok": False, "message": f"Target '{target}' not in columns."}

    predictors = [n for n in names if n != target]
    if not predictors:
        return {"ok": False, "message": "No predictors available."}

    limit = len(predictors) if max_features is None else min(int(max_features), len(predictors))
    selected: List[str] = []
    history: List[Dict] = []
    remaining = list(predictors)
    best_adj = -np.inf

    for _ in range(limit):
        trial_best = None
        trial_adj = best_adj
        trial_fit = None
        for cand in remaining:
            cols_try = [target] + selected + [cand]
            # Rebuild submatrix in that column order
            idx = [names.index(c) for c in cols_try]
            sub = np.asarray(matrix, dtype=float)[:, idx]
            fit = ols_regression(sub, cols_try, target)
            if not fit.get("ok"):
                continue
            adj = fit["adj_r2"]
            if adj > trial_adj + 1e-15:
                trial_adj = adj
                trial_best = cand
                trial_fit = fit

        if trial_best is None:
            break
        gain = trial_adj - (best_adj if np.isfinite(best_adj) else -np.inf)
        # First feature: accept if adj_r2 is finite; later require min gain
        if selected and gain < min_r2_gain:
            break

        selected.append(trial_best)
        remaining.remove(trial_best)
        best_adj = trial_adj
        history.append(
            {
                "step": len(selected),
                "added": trial_best,
                "features": list(selected),
                "r2": trial_fit["r2"],
                "adj_r2": trial_fit["adj_r2"],
                "rmse": trial_fit["rmse"],
                "gain_adj_r2": float(gain) if selected else float(trial_fit["adj_r2"]),
            }
        )

    return {
        "ok": True,
        "message": "",
        "target": target,
        "selected": selected,
        "history": history,
        "final_adj_r2": float(best_adj) if selected else float("nan"),
    }
