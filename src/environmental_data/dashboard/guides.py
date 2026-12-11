"""Interpretation guide for Environmental Data Processing."""

from dash import html

from src.utils.dashboard_styles import COLORS, guide_header_cells

from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def create_environmental_guide():
    header_styles, header_labels = guide_header_cells(
        "Measure", "Description", "Interpretation"
    )
    return html.Div(
        [
            html.H3("Environmental Data Processing Guide", style=styles["section_heading"]),
            html.P(
                "Open NetCDF (and GRIB when cfgrib/eccodes are installed), inspect "
                "variables and coordinates, then extract a point time series into the "
                "same DateTime + column format used by other Ground-Insight tools.",
                style={"color": COLORS["text_muted"], "marginBottom": "12px"},
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(label, style=style)
                                for label, style in zip(header_labels, header_styles)
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    _cell("NetCDF"),
                                    _cell("Self-describing gridded weather/ocean/climate files."),
                                    _cell(
                                        "Primary supported format via xarray + netCDF4."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("GRIB", bg=COLORS["light"]),
                                    _cell(
                                        "WMO gridded format used by many NWP centres.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Optional: needs cfgrib and a working eccodes library. "
                                        "If unavailable, use NetCDF exports instead.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Coordinates"),
                                    _cell(
                                        "Detected time / lat / lon / level names from common aliases."
                                    ),
                                    _cell(
                                        "Extraction requires identifiable lat and lon. "
                                        "Level defaults to the first index when present."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Spatial extract", bg=COLORS["light"]),
                                    _cell(
                                        "Point: nearest, linear, or IDW. BBox: spatial mean "
                                        "over a lat/lon box. Lon is auto-aligned to 0–360 or ±180 grids.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Use bbox for catchment-scale rainfall; IDW when the "
                                        "field is smooth between nodes.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Resample / units"),
                                    _cell(
                                        "Optional daily (or other) aggregation and registered "
                                        "unit conversions (mm↔m, °C↔K, Pa↔hPa, …)."
                                    ),
                                    _cell(
                                        "Only listed conversions are allowed — no silent guesses."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Output table", bg=COLORS["light"]),
                                    _cell(
                                        "DateTime + named value column — same wide layout as "
                                        "groundwater CSVs.",
                                        bg=COLORS["light"],
                                    ),
                                    _cell(
                                        "Save/export the table and load it with your wells, or "
                                        "Publish to session as mm_Rain (or keep the column name), "
                                        "then open Forecasting / Drought / Anomaly from the menu.",
                                        bg=COLORS["light"],
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": f"1px solid {COLORS['border']}",
                },
            ),
        ],
        style=styles["guide_container"],
    )
