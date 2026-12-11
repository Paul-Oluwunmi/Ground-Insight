"""
Explicit thresholds for anomaly detection.

Core UI: Z-Score (±2σ upper/lower), Modified Z-Score, Rate-of-Change.
Other methods remain in detect.py but are parked out of the default UI.

Plot / badge colours use the shared Ground-Insight suite
(``src.utils.dashboard_styles.COLORS``) so guides and plots match other tools.
"""

from src.utils.dashboard_styles import COLORS as _SUITE

# Z-score: flag |z| greater than this (standard deviations from the mean).
# Red upper/lower band on the plot when selected.
ZSCORE_THRESHOLD = 2.0

# Modified Z-score (MAD-based); Iglewicz–Hoaglin style cutoff.
MODIFIED_Z_THRESHOLD = 3.5
MODIFIED_Z_SCALE = 0.6745

# IQR fence multiplier (Tukey). Parked from default UI.
IQR_MULTIPLIER = 1.5

# Rate-of-change: flag steps above this percentile of |diff(y)|.
RATE_OF_CHANGE_PERCENTILE = 95.0

# Rolling window Z-score. Parked from default UI.
ROLLING_MIN_POINTS = 30
ROLLING_Z_THRESHOLD = 2.5

# Seasonal residual anomalies (needs ≥ 2 years of daily series). Parked from default UI.
SEASONAL_MIN_POINTS = 365
SEASONAL_MIN_DAILY = 365 * 2
SEASONAL_PERIOD = 365
SEASONAL_RESID_Z = 2.5

# Featured detectors — Z-Score is primary for clear ±2σ upper/lower thresholds.
PRIMARY_METHOD = "Z-Score"
CORE_METHODS = ["Z-Score", "Modified Z-Score", "Rate-of-Change"]
# Methods that classify UPPER vs LOWER against a level threshold.
LEVEL_METHODS = ["Z-Score", "Modified Z-Score", "IQR"]

METHOD_COLORS = {
    "Z-Score": _SUITE["primary"],          # #3498db
    "IQR": _SUITE["warning"],              # #e67e22
    "Modified Z-Score": _SUITE["success"], # #27ae60
    "Rate-of-Change": "#8e44ad",           # jump accent
    "Rolling Statistics": _SUITE["secondary"],
    "Seasonal Analysis": _SUITE["info"],
}

METHOD_SYMBOLS = {
    "Z-Score": "circle",
    "IQR": "square",
    "Modified Z-Score": "diamond",
    "Rate-of-Change": "cross",
    "Rolling Statistics": "x",
    "Seasonal Analysis": "triangle-up",
}

# Marker / badge colours on the anomaly plot (UPPER / LOWER / JUMP)
SIDE_COLORS = {
    "UPPER": _SUITE["danger"],        # #c0392b — same red as ±2σ lines
    "LOWER": _SUITE["primary_dark"],  # #2980b9 — suite blue
    "JUMP": "#8e44ad",                # purple — sudden steps
}

# Threshold line colours on the plot
LINE_COLORS = {
    "zscore": _SUITE["danger"],       # red ±2σ
    "modified_z": _SUITE["success"],  # green MAD fences
    "mean": _SUITE["secondary"],      # grey mean
    "within": "#aed6f1",              # light blue “normal” points
}
