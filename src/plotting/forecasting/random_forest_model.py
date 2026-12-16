"""
Recursive multi-step Random Forest forecast on change-from-origin targets.

The forest predicts the one-day change in level (see ``features``), so the
forecast can go above or below any level seen in training, unlike a forest
that predicts the level itself.
"""

from __future__ import annotations

import pandas as pd

from .constants import MIN_RF_FEATURE_ROWS, RF_RANDOM_STATE
from .features import choose_features, make_origin_data, rollout
from .settings import ForecastSettings, resolve


def forecast_random_forest(
    train: pd.DataFrame,
    horizon: int,
    use_rainfall: bool = True,
    settings: ForecastSettings = None,
) -> pd.Series:
    """
    Fit a Random Forest on one-day level changes, then recurse ``horizon`` days.

    Rainfall features are used only when ``use_rainfall`` is on and rainfall was
    observed recently. Future rainfall is unknown, so future days use the usual
    rainfall for that time of year (not a rainfall forecast).

    Feature importances are attached as ``result.attrs['feature_importance']``.
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except Exception as exc:
        raise ImportError(
            "Random Forest is unavailable in this environment "
            f"(scikit-learn/pyarrow import failed: {exc})"
        ) from exc

    s = resolve(settings)
    od = make_origin_data(train, use_rainfall, int(horizon), s)
    X, y, names, use_rain, note = choose_features(od, MIN_RF_FEATURE_ROWS, s)
    if len(y) < MIN_RF_FEATURE_ROWS:
        raise ValueError(
            "Not enough complete rows for Random Forest "
            f"(need >= {MIN_RF_FEATURE_ROWS}, got {len(y)})"
        )

    model = RandomForestRegressor(random_state=RF_RANDOM_STATE, n_jobs=1)
    model.fit(X, y)
    importance = {
        name: float(val) for name, val in zip(names, model.feature_importances_)
    }

    levels = rollout(
        od, use_rain, lambda x: model.predict(x), int(horizon), s
    )
    idx = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    result = pd.Series(levels, index=idx, name="random_forest")
    result.attrs["feature_importance"] = importance
    result.attrs["rf"] = {"target": "one-day change", "rain_used": use_rain, "note": note}
    return result
