"""Run a clustering job and return tables, figures payloads, and status."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from .algorithms import run_algorithm
from .constants import (
    ALL_WELLS,
    DEFAULT_EPS,
    DEFAULT_K,
    DEFAULT_MIN_SAMPLES,
    DEFAULT_RESAMPLE,
    DEFAULT_ROLLING_WINDOW,
    METHOD_LABELS,
    MODE_LABELS,
)
from .data_prep import filter_frame, selected_wells, to_datetime_frame
from .features import (
    daily_features,
    month_features,
    season_year_features,
    site_features,
    site_year_features,
    year_features,
)
from .insights import (
    attach_clusters,
    cluster_summary,
    insight_table,
    pca_coords,
    cluster_year_table,
    year_level_table,
)


def _build_features(mode: str, frame: pd.DataFrame, wells: List[str], use_rainfall: bool):
    if mode == "sites":
        if len(wells) < 2:
            raise ValueError("Site clustering needs at least two wells.")
        return site_features(frame, wells)
    if mode == "years":
        if len(wells) != 1:
            raise ValueError("Year clustering needs one selected site.")
        return year_features(frame, wells[0])
    if mode == "site_years":
        return site_year_features(frame, wells)
    if mode == "months":
        return month_features(frame, wells)
    if mode == "season_years":
        return season_year_features(frame, wells)
    if mode == "daily":
        return daily_features(frame, wells, use_rainfall=use_rainfall)
    raise ValueError(f"Unknown cluster mode: {mode}")


def run_clustering(
    data,
    well_columns: Sequence[str],
    *,
    mode: str = "sites",
    wells=ALL_WELLS,
    method: str = "kmeans",
    n_clusters=DEFAULT_K,
    start=None,
    end=None,
    year=None,
    season=None,
    resample_freq: str = DEFAULT_RESAMPLE,
    use_rolling_mean: bool = True,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    include_rainfall: bool = False,
    eps=DEFAULT_EPS,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> Dict:
    """Filter data, build features, cluster, and assemble result tables."""
    raw = to_datetime_frame(data)
    chosen = selected_wells(well_columns, wells)
    if mode == "years" and len(chosen) != 1:
        raise ValueError("Select one site to cluster years.")

    has_rain = "mm_Rain" in raw.columns
    use_rain = bool(include_rainfall and has_rain and mode == "daily")
    frame = filter_frame(
        raw,
        chosen,
        start=start,
        end=end,
        year=year,
        season=season,
        resample_freq=resample_freq,
        use_rolling_mean=use_rolling_mean,
        rolling_window=rolling_window,
        include_rainfall=use_rain,
    )
    if frame.empty:
        raise ValueError("No data left after the date / year / season filters.")

    features, meta = _build_features(mode, frame, chosen, use_rain)
    if features.empty or meta.empty:
        raise ValueError("Not enough complete records to build cluster features.")

    fit = run_algorithm(
        features,
        method,
        n_clusters=n_clusters,
        eps=eps,
        min_samples=min_samples,
    )
    labelled = attach_clusters(meta.reset_index(drop=True), fit["labels"].reset_index(drop=True))
    coords = pca_coords(fit["matrix"])
    labelled["PC1"] = coords["PC1"].to_numpy()
    labelled["PC2"] = coords["PC2"].to_numpy()

    summary = cluster_summary(labelled, frame=frame, mode=mode)
    method_label = METHOD_LABELS.get(method, method)
    insights = insight_table(
        labelled,
        summary,
        mode=mode,
        method_label=method_label,
        silhouette=fit["silhouette"],
    )

    quality = pd.DataFrame(
        [
            {
                "Mode": MODE_LABELS.get(mode, mode),
                "Method": method_label,
                "Items": int(len(labelled)),
                "Clusters": int(fit["n_clusters"]),
                "k used": fit["k"] if fit["k"] is not None else "—",
                "Silhouette": (
                    round(float(fit["silhouette"]), 3) if fit["silhouette"] is not None else "—"
                ),
                "Noise": int(fit["noise"]),
                "Rainfall used": "Yes" if use_rain else "No",
            }
        ]
    )

    membership_cols = [
        c
        for c in [
            "Well",
            "Year",
            "Month",
            "Season",
            "Date",
            "Cluster name",
            "Mean level (m)",
            "Min level (m)",
            "Max level (m)",
            "Peak month",
            "Dominant season",
            "N",
        ]
        if c in labelled.columns
    ]
    membership = labelled[membership_cols].copy()

    tables = {
        "Insights": insights,
        "Cluster summary": summary,
        "Membership": membership,
        "Quality": quality,
    }
    years = year_level_table(frame, labelled)
    if not years.empty:
        tables["Years"] = years
    cluster_years = cluster_year_table(frame, labelled, mode)
    if not cluster_years.empty:
        tables["Cluster years"] = cluster_years.drop(columns=["Colour"], errors="ignore")
    if fit["k_search"] is not None and not fit["k_search"].empty:
        tables["k search"] = fit["k_search"]

    status = (
        f"{MODE_LABELS.get(mode, mode)} · {method_label} · "
        f"{fit['n_clusters']} clusters · {len(labelled)} items"
    )
    return {
        "mode": mode,
        "method": method,
        "wells": chosen,
        "frame": frame,
        "labelled": labelled,
        "tables": tables,
        "cluster_years": cluster_years,
        "explained": coords.attrs.get("explained", (0.0, 0.0)),
        "status": status,
        "fit": fit,
    }
