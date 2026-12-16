"""
Explicit drought-index constants.
"""

import scipy.stats as scs

# Number of calendar months aggregated for each selected timescale.
# Indices are computed on MONTHLY values (one value per calendar month), the
# standard approach for SPI / SGI.
TIMESCALE_MONTHS = {1: 1, 3: 3, 6: 6, 12: 12}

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

# Minimum record length (months of valid index input) before an index is computed.
# Distribution fits are done per calendar month, so ~5 years is the practical floor;
# the UI warns when the record is shorter than RECOMMENDED_REF_YEARS.
MIN_SPI_MONTHS = 60
MIN_RAI_MONTHS = 24
# Minimum valid values per calendar month for the SGI empirical CDF.
MIN_SGI_PER_MONTH = 5

# A month is used only if enough days have data (otherwise it is treated as missing,
# never as zero rainfall).
MIN_MONTH_COVERAGE_RAIN = 0.8
MIN_MONTH_COVERAGE_GW = 0.3

# Soft recommendation shown in the summary (years of record).
RECOMMENDED_REF_YEARS = 30

# Reference-period modes for SPI/SGI fitting.
# "full" = fit on the entire series; "first_N" = first N calendar years;
# "last_N" = last N calendar years; "range" = inclusive calendar year range.
REF_PERIOD_MODES = ("full", "first_30", "last_30", "custom")
DEFAULT_REF_MODE = "full"

# Drought-event definition used by the event table and summary counts.
# A drought event is a run of consecutive calendar months with index ≤ EVENT_THRESHOLD
# lasting at least EVENT_MIN_DURATION_MONTHS months. Missing months break events.
EVENT_THRESHOLD = -1.0
EVENT_MIN_DURATION_MONTHS = 1

# Severity band edges for SPI/SGI-style standardised indices (McKee-style cutoffs).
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
