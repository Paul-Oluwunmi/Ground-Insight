"""
Explicit drought-index constants.

Thresholds and timescale mappings live here so event detection and SPI fitting
do not rely on scattered magic numbers.
"""

import scipy.stats as scs

# Rolling window length (days) for each selected timescale (months).
# 1 month ≈ 30 days, 3 ≈ 90, 6 ≈ 180, 12 ≈ 365.
TIMESCALE_DAYS = {
    1: 30,
    3: 90,
    6: 180,
    12: 365,
}

# SPI probability distributions accepted by spei.spi via scipy.stats.
SPI_DISTRIBUTIONS = {
    "gamma": scs.gamma,
    "pearson3": scs.pearson3,
    "fisk": scs.fisk,
    "lognorm": scs.lognorm,
}

DEFAULT_SPI_DISTRIBUTION = "gamma"
DEFAULT_RAINFALL_COLUMN = "mm_Rain"
DEFAULT_FIT_FREQ = "ME"

# Minimum rolling windows before SPI / RAI are attempted.
# 360 daily windows ≈ 1 year of aggregated history after a 1-month window;
# still short of WMO multi-decade preference, so the UI warns when short.
MIN_SPI_WINDOWS = 360
MIN_RAI_WINDOWS = 180
# Soft recommendation shown in the summary (years of record).
RECOMMENDED_REF_YEARS = 30

# Reference-period modes for SPI/SGI fitting.
# "full" = fit on the entire series; "first_N" = first N calendar years;
# "last_N" = last N calendar years; "range" = inclusive calendar year range.
REF_PERIOD_MODES = ("full", "first_30", "last_30", "custom")
DEFAULT_REF_MODE = "full"

# Drought-event definition used by the event table and summary counts.
# A drought event is a contiguous run with index ≤ EVENT_THRESHOLD lasting
# at least EVENT_MIN_DURATION_DAYS days.
EVENT_THRESHOLD = -1.0
EVENT_MIN_DURATION_DAYS = 7

# Severity band edges for SPI/SGI-style standardized indices (McKee-style cutoffs).
SEVERITY_BANDS = [
    (-10, -2.0, "rgba(153, 0, 0, 0.18)", "Extreme drought (≤ -2.0)"),
    (-2.0, -1.5, "rgba(230, 0, 0, 0.14)", "Severe drought (−2.0 to −1.5)"),
    (-1.5, -1.0, "rgba(255, 128, 0, 0.14)", "Moderate drought (−1.5 to −1.0)"),
    (-1.0, 1.0, "rgba(46, 204, 113, 0.10)", "Near normal (−1.0 to 1.0)"),
    (1.0, 1.5, "rgba(52, 152, 219, 0.12)", "Moderately wet (1.0 to 1.5)"),
    (1.5, 2.0, "rgba(41, 128, 185, 0.14)", "Severely wet (1.5 to 2.0)"),
    (2.0, 10, "rgba(0, 51, 102, 0.14)", "Extremely wet (≥ 2.0)"),
]

# Max drought events shown in the UI table (full count still appears in text).
EVENTS_TABLE_MAX_ROWS = 50
