"""
Public plotting facade for drought indices (figures + tables).
"""

from .figures import create_heatmap_figure, create_index_figure
from .tables import create_events_table, create_summary_table

__all__ = [
    "create_index_figure",
    "create_heatmap_figure",
    "create_summary_table",
    "create_events_table",
]
