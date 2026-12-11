"""
Hydrological process helpers (UI-agnostic).

rainfall_response — cross-correlation / lag analysis between rainfall and groundwater
"""

from .rainfall_response import analyse_rainfall_groundwater_response

__all__ = ["analyse_rainfall_groundwater_response"]
