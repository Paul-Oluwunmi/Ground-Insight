"""Interpretation guide for Groundwater Clustering."""

from dash import html

from src.utils.dashboard_styles import guide_header_cells

from .styles import styles


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def create_cluster_guide():
    header_styles, header_labels = guide_header_cells(
        "Control", "What it does", "How to read it"
    )
    rows = [
        (
            "Sites",
            "Each well is one item. Features are level stats, NZ season means, monthly shape, and slope.",
            "Groups wells that behave alike. Use with two or more sites.",
        ),
        (
            "Years",
            "Each calendar year at one site is one item, using the monthly hydrograph shape.",
            "Finds wet, dry, or unusually peaked years at that well.",
        ),
        (
            "Site–years",
            "Each well × year is one item. Works for one site or the full network.",
            "Shows which site-years share the same annual pattern.",
        ),
        (
            "Months",
            "Each well × month is one item (mean, range, and month position).",
            "Separates high-recharge months from low summer months.",
        ),
        (
            "Season–years",
            "Each NZ season block (for example Winter 2019) is one item.",
            "Compares summer lows and winter highs across years and sites.",
        ),
        (
            "Daily records",
            "Each day is one item. Levels are scaled within each well; rainfall can be added.",
            "Highlights peak days versus recession days on the hydrograph.",
        ),
        (
            "K-Means / Hierarchical / GMM / BIRCH / Spectral",
            "Partition methods. Set k to any whole number from 2 up to one less than the item count, or Auto to pick k by silhouette.",
            "Higher silhouette means tighter, better separated groups.",
        ),
        (
            "DBSCAN / OPTICS",
            "Density methods. Leave eps blank to set the neighbourhood from the data. They choose the count of groups and can mark noise.",
            "Noise points are unusual days, months, or sites — not a failed run.",
        ),
        (
            "Mean shift",
            "Finds groups from the data density; k is not required.",
            "Useful when you do not want to guess the number of clusters.",
        ),
        (
            "Cluster maps",
            "PCA shows separation. Cluster level by year shows which years each group was high or low. The cluster heatmaps show month, year, and level together.",
            "Each cluster map uses that cluster colour. Read one row as one year. Stronger colour is higher groundwater. Month names and the groundwater plot use NZ season colours: Summer brown, Autumn orange, Winter blue, Spring green.",
        ),
    ]
    return html.Div(
        [
            html.H3("Clustering guide", style=styles["section_heading"]),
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
                            html.Tr([_cell(a), _cell(b), _cell(c)])
                            for a, b, c in rows
                        ]
                    ),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style=styles["guide_container"],
    )
