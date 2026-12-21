"""
Statistical Analysis Module for Groundwater Data

Well comparison (hypothesis testing), multivariate analysis
(correlation, regression, PCA, feature selection), and
rainfall–groundwater response (lag / cross-correlation).
"""

from typing import List

import dash
import polars as pl

from .callbacks import register_callbacks
from .layout import create_layout


def run_statistical_analysis(data, well_columns: List[str]) -> None:
    """
    Run the statistical analysis application with the provided data.

    Parameters
    ----------
    data : pandas.DataFrame or polars.DataFrame
        Groundwater data with DateTime column and well columns
    well_columns : List[str]
        List of well column names to analyze
    """
    try:
        from src.session import get_workspace
        from src.session.resolve import resolve_analysis_data

        data_pd, well_columns = resolve_analysis_data(data, well_columns)
        print(get_workspace().status_text())

        # Convert to polars if it's not already
        if not isinstance(data_pd, pl.DataFrame):
            data = pl.from_pandas(data_pd)
        else:
            data = data_pd

        # Extract year and month using polars expressions
        data = data.with_columns(
            [
                pl.col("DateTime").dt.year().alias("Year"),
                pl.col("DateTime").dt.strftime("%b").alias("Month"),
            ]
        )

        has_rainfall = "mm_Rain" in data.columns

        from src.utils.dashboard_styles import create_dash_app

        app = create_dash_app(__name__)

        app.layout = create_layout(well_columns, has_rainfall=has_rainfall)
        register_callbacks(app, data, well_columns)

        from src.utils.dashboard_styles import dash_bind_host

        app.run(debug=False, host=dash_bind_host(), port=8050)

    except Exception as e:
        print(f"Error starting application: {str(e)}")
        raise
