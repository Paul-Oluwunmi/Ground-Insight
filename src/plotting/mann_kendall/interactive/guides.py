"""Interpretation guide for Interactive Mann-Kendall."""

from dash import html

from src.utils.dashboard_styles import guide_header_cells

from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def create_mk_guide():
    """Guide table: Method | Description | Interpretation."""
    header_styles, header_labels = guide_header_cells(
        "Method", "Description", "Interpretation"
    )

    return html.Div(
        [
            html.H3("Mann-Kendall guide", style=styles["section_heading"]),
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
                                    _cell("All analyses"),
                                    _cell(
                                        "Full suite: Original, Hamed–Rao, Yue–Wang, Sen’s slope, "
                                        "Seasonal, Hydro year, Yearly stats, Time evolution, "
                                        "and Duration & low flow."
                                    ),
                                    _cell(
                                        "Use as the default overview. Open result tabs for "
                                        "each analysis block."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Original Mann-Kendall"),
                                    _cell(
                                        "Non-parametric trend test on the full series, "
                                        "with slope in m/day and mm/year."
                                    ),
                                    _cell(
                                        "Increasing / decreasing / no trend with p-value. "
                                        "p < 0.05 is commonly treated as significant."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Hamed–Rao Mann-Kendall"),
                                    _cell("Autocorrelation-robust Mann-Kendall."),
                                    _cell(
                                        "Prefer when daily/weekly levels are serially "
                                        "correlated and plain MK may overstate significance."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Yue–Wang Mann-Kendall"),
                                    _cell("Autocorrelation-robust Mann-Kendall."),
                                    _cell(
                                        "Alternative autocorrelation correction; compare "
                                        "with Hamed–Rao and Original."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Sen’s slope"),
                                    _cell(
                                        "Non-parametric rate of change, reported as "
                                        "m/day and mm/year. Also drawn on the level plot."
                                    ),
                                    _cell(
                                        "Use for magnitude of change; pair with an MK "
                                        "test for significance."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Seasonal Mann-Kendall"),
                                    _cell(
                                        "Overall seasonal MK plus monthly/NZ seasons, "
                                        "years, decades, and pairwise tables."
                                    ),
                                    _cell(
                                        "Use when levels have a clear yearly cycle so "
                                        "seasonality does not masquerade as trend."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Hydrological year"),
                                    _cell(
                                        "July–June year statistics (raw and rolling mean)."
                                    ),
                                    _cell(
                                        "Shows min/max/mean and NZ season of extremes "
                                        "within each hydrological year."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Yearly statistics"),
                                    _cell(
                                        "Calendar-year min/max/mean with NZ season of extremes."
                                    ),
                                    _cell(
                                        "Useful for comparing wet/dry years; season cells "
                                        "are colour-coded."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Time evolution"),
                                    _cell(
                                        "Rolling time windows with MK on each block."
                                    ),
                                    _cell(
                                        "Shows how trend direction and slope change "
                                        "across successive windows."
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    _cell("Duration & low flow"),
                                    _cell(
                                        "Rising/declining spell durations and days below "
                                        "10th / 5th percentiles."
                                    ),
                                    _cell(
                                        "Summarises how long levels fall or rise, and how "
                                        "often they sit in the low tail."
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginBottom": "20px"},
            ),
        ]
    )
