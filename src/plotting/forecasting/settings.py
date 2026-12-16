"""
User-adjustable forecasting settings.

Every value that is a judgement call (how wide the band is, how many earlier
tests to run, model limits, ...) lives here as a field with a default taken from
``constants.py``. The dashboard shows them under "Advanced settings" so nobody is
stuck with another person's guess. Nothing below depends on a particular well,
file or site.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

from . import constants as C


@dataclass(frozen=True)
class ForecastSettings:
    # --- Your data ---------------------------------------------------------
    rainfall_column: str = C.DEFAULT_RAINFALL_COLUMN

    # --- Prediction band and scoring ----------------------------------------
    interval_coverage: float = C.INTERVAL_UPPER_Q - C.INTERVAL_LOWER_Q
    n_origins: int = C.DEFAULT_N_ORIGINS
    origin_step: Optional[int] = None  # None = automatic (see step_for)
    event_quantile: float = C.DROUGHT_EVENT_QUANTILE

    # --- Rainfall assumptions -------------------------------------------------
    rain_recent_days: int = C.RAINFALL_FILL_DAYS
    rain_feature_windows: Tuple[int, ...] = C.RAIN_FEATURE_WINDOWS

    # --- Model limits and sizes -----------------------------------------------
    seasonal_period: int = C.SARIMAX_SEASONAL_PERIOD
    max_gap_days: int = C.MAX_INTERP_GAP_DAYS
    lags: Tuple[int, ...] = C.RF_LAGS
    roll_windows: Tuple[int, ...] = C.RF_ROLL_WINDOWS
    seasonal_naive_days: int = C.SEASONAL_NAIVE_LAG_DAYS
    seasonal_naive_search_days: int = C.SEASONAL_NAIVE_SEARCH_DAYS

    # --- Data-quality check and plot ------------------------------------------
    shift_alpha: float = C.PETTITT_ALPHA
    history_days: int = C.HISTORY_PLOT_DAYS

    # --- Derived values ---------------------------------------------------------
    @property
    def lower_q(self) -> float:
        return (1.0 - self.interval_coverage) / 2.0

    @property
    def upper_q(self) -> float:
        return 1.0 - self.lower_q

    def step_for(self, horizon: int) -> int:
        """Days between earlier tests: your choice, or automatic."""
        if self.origin_step:
            return int(self.origin_step)
        return max(C.MIN_AUTO_ORIGIN_STEP, int(horizon) // 2)

    def validate(self) -> "ForecastSettings":
        """Raise ValueError with a plain-language message for a bad setting."""

        def need(ok: bool, message: str) -> None:
            if not ok:
                raise ValueError(message)

        need(0.5 <= self.interval_coverage < 1.0, "Prediction band must cover between 50% and 99%.")
        need(2 <= self.n_origins <= 60, "Number of earlier tests must be between 2 and 60.")
        need(self.origin_step is None or self.origin_step >= 1, "Days between tests must be 1 or more.")
        need(0.0 < self.event_quantile < 0.5, "Low-water event must be between 1% and 49%.")
        need(self.rain_recent_days >= 1, "Recent rainfall days must be 1 or more.")
        need(
            len(self.rain_feature_windows) > 0 and all(w >= 1 for w in self.rain_feature_windows),
            "Rainfall windows must be whole numbers of days, 1 or more.",
        )
        need(self.seasonal_period >= 2, "Seasonal period must be 2 days or more.")
        need(self.max_gap_days >= 0, "Gap limit cannot be negative.")
        need(len(self.lags) > 0 and all(l >= 1 for l in self.lags), "Lags must be whole numbers of days, 1 or more.")
        need(
            len(self.roll_windows) > 0 and all(w >= 2 for w in self.roll_windows),
            "Averaging windows must be whole numbers of days, 2 or more.",
        )
        need(self.seasonal_naive_days >= 1, "Seasonal-naive lag must be 1 day or more.")
        need(self.seasonal_naive_search_days >= 0, "Seasonal-naive search window cannot be negative.")
        need(0.0 < self.shift_alpha < 1.0, "Level-shift significance level must be between 0 and 1.")
        need(self.history_days >= 1, "History shown must be 1 day or more.")
        return self


DEFAULT_SETTINGS = ForecastSettings()


def resolve(settings: Optional[ForecastSettings]) -> ForecastSettings:
    """Return ``settings`` or the defaults."""
    return settings if settings is not None else DEFAULT_SETTINGS


def parse_int_list(text, name: str) -> Tuple[int, ...]:
    """'1, 2, 7' -> (1, 2, 7). Raises ValueError with a plain message."""
    if text is None or str(text).strip() == "":
        raise ValueError(f"{name}: enter whole numbers separated by commas, for example 1, 7, 30.")
    try:
        values = tuple(int(float(p)) for p in str(text).replace(";", ",").split(",") if p.strip())
    except ValueError as exc:
        raise ValueError(f"{name}: enter whole numbers separated by commas, for example 1, 7, 30.") from exc
    if not values:
        raise ValueError(f"{name}: enter at least one number.")
    return tuple(sorted(set(values)))


def settings_from_inputs(**raw) -> ForecastSettings:
    """
    Build validated settings from dashboard inputs.

    Blank inputs fall back to the default for that setting. Percentages are
    entered as whole numbers (80 for 80%).
    """
    base = DEFAULT_SETTINGS

    def num(key, default, cast=float):
        v = raw.get(key)
        if v is None or v == "":
            return default
        return cast(v)

    kw = {}
    if raw.get("rainfall_column"):
        kw["rainfall_column"] = str(raw["rainfall_column"])
    kw["interval_coverage"] = num("interval_coverage_pct", base.interval_coverage * 100) / 100.0
    kw["n_origins"] = num("n_origins", base.n_origins, int)
    step = raw.get("origin_step")
    kw["origin_step"] = None if step in (None, "") else int(step)
    kw["event_quantile"] = num("event_quantile_pct", base.event_quantile * 100) / 100.0
    kw["rain_recent_days"] = num("rain_recent_days", base.rain_recent_days, int)
    if raw.get("rain_feature_windows") not in (None, ""):
        kw["rain_feature_windows"] = parse_int_list(raw["rain_feature_windows"], "Rainfall windows")
    kw["seasonal_period"] = num("seasonal_period", base.seasonal_period, int)
    kw["max_gap_days"] = num("max_gap_days", base.max_gap_days, int)
    if raw.get("lags") not in (None, ""):
        kw["lags"] = parse_int_list(raw["lags"], "Lags")
    if raw.get("roll_windows") not in (None, ""):
        kw["roll_windows"] = parse_int_list(raw["roll_windows"], "Averaging windows")
    kw["seasonal_naive_days"] = num("seasonal_naive_days", base.seasonal_naive_days, int)
    kw["seasonal_naive_search_days"] = num("seasonal_naive_search_days", base.seasonal_naive_search_days, int)
    kw["shift_alpha"] = num("shift_alpha", base.shift_alpha)
    kw["history_days"] = num("history_days", base.history_days, int)
    for value in kw.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Settings must be ordinary numbers.")
    return replace(base, **kw).validate()
