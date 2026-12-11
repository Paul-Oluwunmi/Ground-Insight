"""
LAPACK-free gradient boosting for groundwater forecasting.

Implements shallow regression trees and gradient boosting in pure NumPy so the
tool works when scikit-learn/OpenBLAS is unavailable. Supports:

- recursive multi-step (iterate one-day model)
- direct multi-step (one model per lead time; features known at issue time only)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    GBM_LEARNING_RATE,
    GBM_MAX_DEPTH,
    GBM_MIN_LEAF,
    GBM_N_ESTIMATORS,
    GBM_N_THRESHOLDS,
    MIN_GBM_FEATURE_ROWS,
    RAINFALL_FILL_DAYS,
)
from .random_forest_model import make_lag_features


def _best_stump(X: np.ndarray, residual: np.ndarray, n_thresholds: int) -> Dict:
    """Best single split minimising SSE."""
    n, p = X.shape
    best = {
        "feature": 0,
        "threshold": float(np.nanmean(X[:, 0])) if n else 0.0,
        "left_value": float(np.mean(residual)) if n else 0.0,
        "right_value": float(np.mean(residual)) if n else 0.0,
        "sse": float(np.sum((residual - residual.mean()) ** 2)) if n else 0.0,
    }
    if n < 2 * GBM_MIN_LEAF:
        return best

    for j in range(p):
        col = X[:, j]
        finite = np.isfinite(col)
        if int(finite.sum()) < 2 * GBM_MIN_LEAF:
            continue
        vals = col[finite]
        qs = np.linspace(0.15, 0.85, max(3, min(n_thresholds, 9)))
        thresholds = np.unique(np.quantile(vals, qs))
        for thr in thresholds:
            left = col <= thr
            n_l = int(left.sum())
            n_r = n - n_l
            if n_l < GBM_MIN_LEAF or n_r < GBM_MIN_LEAF:
                continue
            mu_l = float(np.mean(residual[left]))
            mu_r = float(np.mean(residual[~left]))
            sse = float(
                np.sum((residual[left] - mu_l) ** 2)
                + np.sum((residual[~left] - mu_r) ** 2)
            )
            if sse < best["sse"]:
                best = {
                    "feature": j,
                    "threshold": float(thr),
                    "left_value": mu_l,
                    "right_value": mu_r,
                    "sse": sse,
                }
    return best


def _grow_tree(
    X: np.ndarray,
    residual: np.ndarray,
    depth: int,
    n_thresholds: int,
) -> Dict:
    n = len(residual)
    node: Dict = {"is_leaf": True, "value": float(np.mean(residual)) if n else 0.0}
    if depth <= 0 or n < 2 * GBM_MIN_LEAF:
        return node

    stump = _best_stump(X, residual, n_thresholds)
    left_mask = X[:, int(stump["feature"])] <= stump["threshold"]
    n_l = int(left_mask.sum())
    n_r = n - n_l
    if n_l < GBM_MIN_LEAF or n_r < GBM_MIN_LEAF:
        return node

    return {
        "is_leaf": False,
        "feature": int(stump["feature"]),
        "threshold": float(stump["threshold"]),
        "left": _grow_tree(X[left_mask], residual[left_mask], depth - 1, n_thresholds),
        "right": _grow_tree(X[~left_mask], residual[~left_mask], depth - 1, n_thresholds),
    }


def _predict_tree(tree: Dict, X: np.ndarray) -> np.ndarray:
    """Vectorised tree prediction via mask recursion."""
    n = X.shape[0]
    out = np.empty(n, dtype=float)

    def _fill(node: Dict, idx: np.ndarray) -> None:
        if idx.size == 0:
            return
        if node["is_leaf"]:
            out[idx] = node["value"]
            return
        col = X[idx, node["feature"]]
        left = col <= node["threshold"]
        _fill(node["left"], idx[left])
        _fill(node["right"], idx[~left])

    _fill(tree, np.arange(n))
    return out


def fit_gradient_boosting(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_estimators: int = GBM_N_ESTIMATORS,
    learning_rate: float = GBM_LEARNING_RATE,
    max_depth: int = GBM_MAX_DEPTH,
    n_thresholds: int = GBM_N_THRESHOLDS,
) -> Dict:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    X, y = X[mask], y[mask]
    if len(y) < 2:
        raise ValueError("Need at least 2 finite rows to fit gradient boosting.")

    f0 = float(np.mean(y))
    trees: List[Dict] = []
    pred = np.full(len(y), f0, dtype=float)
    for _ in range(int(n_estimators)):
        resid = y - pred
        tree = _grow_tree(X, resid, depth=int(max_depth), n_thresholds=int(n_thresholds))
        update = _predict_tree(tree, X)
        pred = pred + learning_rate * update
        trees.append(tree)

    return {
        "f0": f0,
        "trees": trees,
        "learning_rate": float(learning_rate),
        "n_estimators": len(trees),
        "max_depth": int(max_depth),
    }


def predict_gradient_boosting(model: Dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    pred = np.full(X.shape[0], float(model["f0"]), dtype=float)
    lr = float(model["learning_rate"])
    for tree in model["trees"]:
        pred = pred + lr * _predict_tree(tree, X)
    return pred


def forecast_gradient_boosting(
    train: pd.DataFrame,
    horizon: int,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.Series:
    """Recursive multi-step GBM: fit one-day-ahead model, iterate ``horizon`` times."""
    feat, feature_cols = make_lag_features(train, rainfall_column)
    if len(feat) < MIN_GBM_FEATURE_ROWS:
        raise ValueError(
            "Not enough rows after lag feature construction for gradient boosting "
            f"(need ≥ {MIN_GBM_FEATURE_ROWS}, got {len(feat)})"
        )

    model = fit_gradient_boosting(feat[feature_cols].values, feat["level"].values)

    keep_cols = ["level"]
    if rainfall_column in train.columns:
        keep_cols.append(rainfall_column)
    history = train[keep_cols].copy()
    rain_fill = None
    if rainfall_column in history.columns:
        rain_fill = float(history[rainfall_column].tail(RAINFALL_FILL_DAYS).mean())

    preds = []
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    for step_time in idx:
        feat_known, cols = make_lag_features(history, rainfall_column)
        x_last = feat_known[cols].iloc[[-1]].values
        yhat = float(predict_gradient_boosting(model, x_last)[0])
        preds.append(yhat)
        row = {"level": yhat}
        if rain_fill is not None:
            row[rainfall_column] = rain_fill
        history.loc[step_time] = row

    result = pd.Series(preds, index=idx, name="gradient_boosting")
    result.attrs["gbm"] = {
        "strategy": "recursive",
        "n_estimators": model["n_estimators"],
        "max_depth": model["max_depth"],
        "learning_rate": model["learning_rate"],
        "features": feature_cols,
    }
    return result


def _feature_matrix_once(
    train: pd.DataFrame,
    rainfall_column: str,
) -> Tuple[pd.DataFrame, List[str], pd.Series]:
    feat, feature_cols = make_lag_features(train, rainfall_column)
    return feat, feature_cols, train["level"].astype(float)


def forecast_gradient_boosting_direct(
    train: pd.DataFrame,
    horizon: int,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.Series:
    """
    Direct multi-step GBM: one model per lead time.

    Features are taken from the forecast origin only (no recursive feedback).
    """
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be ≥ 1")

    feat, feature_cols, y_all = _feature_matrix_once(train, rainfall_column)
    if len(feat) < MIN_GBM_FEATURE_ROWS:
        raise ValueError(
            "Not enough rows for direct multistep GBM "
            f"(need ≥ {MIN_GBM_FEATURE_ROWS}, got {len(feat)})"
        )

    # Precompute integer positions for fast lead lookups
    feat_times = feat.index
    y_index = y_all.index
    time_to_ypos = {t: i for i, t in enumerate(y_index)}
    X_all = feat[feature_cols].to_numpy(dtype=float)
    y_values = y_all.to_numpy(dtype=float)

    x0 = X_all[[-1], :]
    preds: List[float] = []
    models_meta = []

    # Slightly leaner trees for direct (many leads)
    n_est = max(30, GBM_N_ESTIMATORS // 2)

    for lead in range(1, horizon + 1):
        rows_x = []
        rows_y = []
        for i, t in enumerate(feat_times):
            target_time = t + pd.Timedelta(days=lead)
            j = time_to_ypos.get(target_time)
            if j is None:
                continue
            yt = y_values[j]
            if not np.isfinite(yt):
                continue
            rows_x.append(X_all[i])
            rows_y.append(yt)

        if len(rows_y) < max(20, MIN_GBM_FEATURE_ROWS // 2):
            preds.append(float("nan"))
            models_meta.append({"lead": lead, "n": int(len(rows_y)), "ok": False})
            continue

        X = np.vstack(rows_x)
        y = np.asarray(rows_y, dtype=float)
        model = fit_gradient_boosting(
            X,
            y,
            n_estimators=n_est,
            max_depth=min(GBM_MAX_DEPTH, 2),
        )
        yhat = float(predict_gradient_boosting(model, x0)[0])
        preds.append(yhat)
        models_meta.append(
            {"lead": lead, "n": int(len(y)), "ok": True, "n_estimators": model["n_estimators"]}
        )

    last = float(train["level"].iloc[-1])
    cleaned = []
    for p in preds:
        if np.isfinite(p):
            last = float(p)
            cleaned.append(last)
        else:
            cleaned.append(last)

    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    result = pd.Series(cleaned, index=idx, name="gradient_boosting_direct")
    result.attrs["gbm"] = {
        "strategy": "direct",
        "features": feature_cols,
        "leads": models_meta,
        "learning_rate": GBM_LEARNING_RATE,
        "max_depth": GBM_MAX_DEPTH,
    }
    return result
