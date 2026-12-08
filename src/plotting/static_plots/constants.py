"""
Static Plots Constants
======================

Constants for static interactive plot visualization.
"""

PLOT_HEIGHT = 900
PLOT_WIDTH = 1600

# Groundwater resampling ladder (hourly omitted on very long records)
GW_INTERVAL_ORDER = [
    "original",
    "hourly",
    "daily",
    "monthly",
    "3-monthly",
    "6-monthly",
    "yearly",
]

# Rainfall: totals, not means — no hourly in the default rain ladder
RAIN_INTERVAL_ORDER = [
    "original",
    "daily",
    "3-monthly",
    "6-monthly",
    "yearly",
]

INTERVAL_COLORS = {
    "original": "#1A1A1A",
    "hourly": "#A23B72",
    "daily": "#2E86AB",
    "monthly": "#C73E1D",
    "3-monthly": "#9B59B6",
    "6-monthly": "#6A994E",
    "yearly": "#F18F01",
}

INTERVAL_DISPLAY_NAMES = {
    "original": "Original Data",
    "hourly": "Hourly",
    "daily": "Daily",
    "monthly": "Monthly",
    "3-monthly": "3-Monthly",
    "6-monthly": "6-Monthly",
    "yearly": "Yearly",
}

# Pandas resample rules (month-start / year-start so labels stay in-range)
RESAMPLE_RULES = {
    "hourly": "h",
    "daily": "D",
    "monthly": "MS",
    "3-monthly": "3MS",
    "6-monthly": "6MS",
    "yearly": "YS",
}

RAINFALL_COLUMN = "mm_Rain"
