"""
POT Dashboard Runner
====================

Function to launch the POT analysis dashboard.
"""

from dash import Dash
import logging

from .create_dashboard import create_pot_dashboard
from src.utils.dashboard_styles import run_dash_app


def run_pot_dashboard(data, location_columns):
    """
    Launch the POT analysis dashboard.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input data containing DateTime and location columns
    location_columns : list
        List of location column names
    """
    try:
        # Create dashboard using modular structure
        app = create_pot_dashboard(data, location_columns)
        
        # Run the server with error handling for already running apps
        print("Starting POT Analysis Dashboard...")
        
        run_dash_app(app, port=8050)
        
    except Exception as e:
        print(f"Error launching POT dashboard: {str(e)}")
        logging.error(f"POT dashboard error: {str(e)}")
        raise
