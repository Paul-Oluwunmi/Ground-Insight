"""
In-memory session / workspace for Ground-Insight.

Keeps the canonical groundwater wide table (DateTime + wells + optional mm_Rain)
in process memory so Environmental Data Processing can publish extracts that
Forecasting, Drought Indices, Anomaly Detection and Statistical Analysis then
consume without re-exporting CSV files.
"""

from .resolve import resolve_analysis_data
from .workspace import Workspace, get_workspace, reset_workspace

__all__ = [
    "Workspace",
    "get_workspace",
    "reset_workspace",
    "resolve_analysis_data",
]
