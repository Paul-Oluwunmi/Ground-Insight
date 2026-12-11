"""
Subplot Module Constants
=========================

Constants for subplot visualization.
"""

from src.plotting.static_plots.constants import (
    INTERVAL_DISPLAY_NAMES,
    RAINFALL_COLUMN,
    RESAMPLE_RULES,
)

# Plot dimensions
PLOT_HEIGHT = 420
PLOT_WIDTH = 800

# One distinct colour per panel (not tied to resampling interval)
SUBPLOT_COLORS = ["#A23B72", "#F18F01", "#C73E1D", "#2E86AB"]

__all__ = [
    "PLOT_HEIGHT",
    "PLOT_WIDTH",
    "SUBPLOT_COLORS",
    "INTERVAL_DISPLAY_NAMES",
    "RAINFALL_COLUMN",
    "RESAMPLE_RULES",
]
