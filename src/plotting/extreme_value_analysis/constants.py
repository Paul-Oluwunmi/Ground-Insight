"""
Constants for Extreme Value Analysis module
"""

# Season colors for visualization
SEASON_COLORS = {
    'Summer': 'rgba(255, 165, 0, 0.8)',  # Orange
    'Autumn': 'rgba(165, 42, 42, 0.8)',  # Brown
    'Winter': 'rgba(30, 144, 255, 0.8)',  # Blue
    'Spring': 'rgba(50, 205, 50, 0.8)'   # Green
}

from src.utils.dashboard_styles import COLORS as COLORS

# Global store for data (will be initialized in main module)
global_store: dict = {}

