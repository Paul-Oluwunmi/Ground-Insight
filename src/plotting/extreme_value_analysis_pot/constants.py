"""
Extreme Value Analysis POT Constants
=====================================

Global constants and configuration for POT (Peaks Over Threshold) analysis.
"""

from typing import Dict, Any

# Global store for POT data
global_store_pot: Dict[str, Any] = {}

from src.utils.dashboard_styles import COLORS as COLORS

SEASON_COLORS = {
    'Summer': 'rgba(255, 165, 0, 0.8)',  # Orange
    'Autumn': 'rgba(165, 42, 42, 0.8)',  # Brown
    'Winter': 'rgba(30, 144, 255, 0.8)',  # Blue
    'Spring': 'rgba(50, 205, 50, 0.8)'   # Green
}

