"""Shared options and defaults for Groundwater Clustering."""

from __future__ import annotations

ALL_WELLS = "__all__"
ALL_YEARS = "__all__"
ALL_SEASONS = "__all__"
AUTO_K = "auto"

MODE_OPTIONS = [
    {"label": "Sites", "value": "sites"},
    {"label": "Years", "value": "years"},
    {"label": "Site–years", "value": "site_years"},
    {"label": "Months", "value": "months"},
    {"label": "Season–years", "value": "season_years"},
    {"label": "Daily", "value": "daily"},
]

METHOD_OPTIONS = [
    {"label": "K-Means", "value": "kmeans"},
    {"label": "Mini-batch K-Means (large daily runs)", "value": "minibatch_kmeans"},
    {"label": "Hierarchical (Ward)", "value": "hierarchical"},
    {"label": "Gaussian mixture", "value": "gmm"},
    {"label": "DBSCAN (density)", "value": "dbscan"},
    {"label": "OPTICS (density)", "value": "optics"},
    {"label": "Spectral clustering", "value": "spectral"},
    {"label": "BIRCH", "value": "birch"},
    {"label": "Mean shift", "value": "mean_shift"},
]

K_METHODS = {
    "kmeans",
    "minibatch_kmeans",
    "hierarchical",
    "gmm",
    "spectral",
    "birch",
}

DENSITY_METHODS = {"dbscan", "optics"}

RESAMPLE_OPTIONS = [
    {"label": "Daily (D)", "value": "D"},
    {"label": "Weekly (W)", "value": "W"},
    {"label": "Monthly (M)", "value": "ME"},
]

SEASON_OPTIONS = [
    {"label": "All seasons", "value": ALL_SEASONS},
    {"label": "Summer", "value": "Summer"},
    {"label": "Autumn", "value": "Autumn"},
    {"label": "Winter", "value": "Winter"},
    {"label": "Spring", "value": "Spring"},
]

DEFAULT_MODE = "sites"
DEFAULT_METHOD = "kmeans"
DEFAULT_K = 3
DEFAULT_RESAMPLE = "D"
DEFAULT_ROLLING_WINDOW = 7
DEFAULT_EPS = None
DEFAULT_MIN_SAMPLES = 5
AUTO_EPS = "auto"
RANDOM_STATE = 42
MIN_POINTS = 1

CLUSTER_COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#e377c2",
    "#8c564b",
    "#bcbd22",
    "#7f7f7f",
]
NOISE_COLOR = "#bdc3c7"

MODE_LABELS = {opt["value"]: opt["label"] for opt in MODE_OPTIONS}
METHOD_LABELS = {opt["value"]: opt["label"] for opt in METHOD_OPTIONS}

MONTH_NAMES = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

# NZ season colours for clustering plots and tables.
# Summer is brown. Autumn uses the warm orange so the two seasons stay distinct.
SEASON_COLORS = {
    "Summer": "#8B4513",
    "Autumn": "#FF6B35",
    "Winter": "#4682B4",
    "Spring": "#32CD32",
}

MONTH_SEASONS = {
    "Jan": "Summer",
    "Feb": "Summer",
    "Mar": "Autumn",
    "Apr": "Autumn",
    "May": "Autumn",
    "Jun": "Winter",
    "Jul": "Winter",
    "Aug": "Winter",
    "Sep": "Spring",
    "Oct": "Spring",
    "Nov": "Spring",
    "Dec": "Summer",
}
