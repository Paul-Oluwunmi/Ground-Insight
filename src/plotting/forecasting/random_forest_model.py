"""
Recursive multi-step Random Forest forecast using lag features.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from .constants import (
    DEFAULT_RAINFALL_COLUMN,
    MIN_RF_FEATURE_ROWS,
    RAINFALL_FILL_DAYS,
    RF_LAGS,
    RF_MAX_DEPTH,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
    RF_ROLL_WINDOWS,
)


def make_lag_features(
    frame: pd.DataFrame,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build lag / rolling features for tabular ML forecasting.

    Rainfall features use lag-1 (and lag-1 7-day sum) so they are known at
    forecast issue time. Same-day rainfall is not used.
    """
    feat = pd.DataFrame(index=frame.index)
    feat["level"] = frame["level"]
    feature_cols: List[str] = []
    for lag in RF_LAGS:
        col = f"lag_{lag}"
        feat[col] = frame["level"].shift(lag)
        feature_cols.append(col)
    for window in RF_ROLL_WINDOWS:
        col = f"roll{window}"
        feat[col] = frame["level"].rolling(window).mean()
        feature_cols.append(col)

    if rainfall_column in frame.columns:
        rain = frame[rainfall_column].fillna(0.0)
        feat["rain_lag1"] = rain.shift(1)
        feat["rain_7_lag1"] = rain.shift(1).rolling(7).sum()
        feature_cols.extend(["rain_lag1", "rain_7_lag1"])

    feat = feat.dropna()
    return feat, feature_cols


def forecast_random_forest(
    train: pd.DataFrame,
    horizon: int,
    rainfall_column: str = DEFAULT_RAINFALL_COLUMN,
) -> pd.Series:
    """
    Fit Random Forest on lag features, then recurse one day at a time.

    Future rainfall is unknown. When rainfall features are used, each future
    step is filled with the mean of the last RAINFALL_FILL_DAYS of training
    rainfall (constant fill for the lag-1 rain feature, not a rainfall forecast).

    Feature importances are attached on the returned Series as
    ``result.attrs['feature_importance']``.
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except Exception as exc:
        raise ImportError(
            "Random Forest is unavailable in this environment "
            f"(scikit-learn/pyarrow import failed: {exc})"
        ) from exc

    feat, feature_cols = make_lag_features(train, rainfall_column)
    if len(feat) < MIN_RF_FEATURE_ROWS:
        raise ValueError(
            "Not enough rows after lag feature construction for Random Forest "
            f"(need ≥ {MIN_RF_FEATURE_ROWS}, got {len(feat)})"
        )

    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE,
        n_jobs=1,
    )
    model.fit(feat[feature_cols].values, feat["level"].values)
    importance = {
        name: float(val)
        for name, val in zip(feature_cols, model.feature_importances_)
    }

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
        yhat = float(model.predict(x_last)[0])
        preds.append(yhat)
        append_row = {"level": yhat}
        if rain_fill is not None:
            append_row[rainfall_column] = rain_fill
        history.loc[step_time] = append_row

    result = pd.Series(preds, index=idx, name="random_forest")
    result.attrs["feature_importance"] = importance
    return result
