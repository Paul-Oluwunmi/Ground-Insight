"""Cluster summaries, peak/season insights, and PCA projection."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .constants import CLUSTER_COLORS, NOISE_COLOR


def cluster_name(cluster_id: int, rank_by_mean: Dict[int, int], n_ranked: int) -> str:
    """Human label: Noise, or Cluster n with High/Typical/Low when there are 2–4 groups."""
    if int(cluster_id) < 0:
        return "Noise"
    cid = int(cluster_id)
    rank = rank_by_mean.get(cid)
    suffix = ""
    if rank is not None and 2 <= n_ranked <= 4:
        if rank == 1:
            suffix = " · High"
        elif rank == n_ranked:
            suffix = " · Low"
        else:
            suffix = " · Mid"
    return f"Cluster {cid}{suffix}"


def pca_coords(matrix: np.ndarray) -> pd.DataFrame:
    n_comp = 2 if matrix.shape[1] >= 2 and matrix.shape[0] >= 2 else 1
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(matrix)
    out = pd.DataFrame({"PC1": coords[:, 0]})
    out["PC2"] = coords[:, 1] if n_comp == 2 else 0.0
    explained = pca.explained_variance_ratio_
    out.attrs["explained"] = (
        float(explained[0]) if len(explained) else 0.0,
        float(explained[1]) if len(explained) > 1 else 0.0,
    )
    return out


def attach_clusters(meta: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    work = meta.copy()
    work["Cluster"] = labels.to_numpy()
    means = (
        work.loc[work["Cluster"] >= 0]
        .groupby("Cluster")["Mean level (m)"]
        .mean()
        .sort_values(ascending=False)
    )
    rank_by_mean = {int(cid): i for i, cid in enumerate(means.index, start=1)}
    n_ranked = len(rank_by_mean)
    work["Cluster name"] = [
        cluster_name(c, rank_by_mean, n_ranked) for c in work["Cluster"]
    ]
    work["Colour"] = [
        NOISE_COLOR if int(c) < 0 else CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)]
        for c in work["Cluster"]
    ]
    return work


def _mode_label(series: pd.Series) -> str:
    clean = series.dropna()
    if clean.empty:
        return "—"
    return str(clean.mode().iloc[0])


def _cluster_series(frame: pd.DataFrame, grp: pd.DataFrame, mode: str) -> pd.Series:
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    if mode == "sites" and "Well" in grp.columns:
        wells = [w for w in grp["Well"] if w in frame.columns]
        if not wells:
            return pd.Series(dtype=float)
        return frame[wells].mean(axis=1).dropna()
    if mode in {"years", "site_years"} and {"Well", "Year"}.issubset(grp.columns):
        pieces = []
        for _, row in grp.iterrows():
            well = row["Well"]
            if well not in frame.columns or pd.isna(row.get("Year")):
                continue
            series = frame[well].dropna()
            pieces.append(series[series.index.year == int(row["Year"])])
        if not pieces:
            return pd.Series(dtype=float)
        return pd.concat(pieces).sort_index()
    return pd.Series(dtype=float)


def cluster_summary(
    labelled: pd.DataFrame,
    frame: Optional[pd.DataFrame] = None,
    mode: str = "sites",
) -> pd.DataFrame:
    from .features import dominant_season_label, peak_label

    rows = []
    for cid, grp in labelled.groupby("Cluster", sort=True):
        name = grp["Cluster name"].iloc[0]
        series = _cluster_series(frame, grp, mode)
        if not series.empty:
            peak = peak_label(series)
            season = dominant_season_label(series)
        else:
            peak = _mode_label(grp["Peak month"]) if "Peak month" in grp.columns else "—"
            season = (
                _mode_label(grp["Dominant season"])
                if "Dominant season" in grp.columns
                else "—"
            )
        rows.append(
            {
                "Cluster": name,
                "N": int(len(grp)),
                "Mean level (m)": float(grp["Mean level (m)"].mean()),
                "Min level (m)": float(grp["Min level (m)"].min()),
                "Max level (m)": float(grp["Max level (m)"].max()),
                "Peak month": peak,
                "Dominant season": season,
            }
        )
    return pd.DataFrame(rows)


def year_level_table(frame: pd.DataFrame, labelled: pd.DataFrame) -> pd.DataFrame:
    """Mean, min, and max level for each well and calendar year."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    cluster_lookup = {}
    if (
        labelled is not None
        and not labelled.empty
        and "Year" in labelled.columns
        and "Well" in labelled.columns
        and "Cluster name" in labelled.columns
    ):
        for _, row in labelled.iterrows():
            if pd.isna(row.get("Year")):
                continue
            key = (row.get("Well"), int(row["Year"]))
            cluster_lookup.setdefault(key, str(row["Cluster name"]))

    rows = []
    for well in frame.columns:
        series = frame[well].dropna()
        if series.empty:
            continue
        for year, grp in series.groupby(series.index.year):
            row = {
                "Well": well,
                "Year": int(year),
                "Mean level (m)": round(float(grp.mean()), 3),
                "Min level (m)": round(float(grp.min()), 3),
                "Max level (m)": round(float(grp.max()), 3),
            }
            cluster = cluster_lookup.get((well, int(year)))
            if cluster:
                row["Cluster"] = cluster
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["Well", "Year"]).reset_index(drop=True)


def cluster_year_table(
    frame: pd.DataFrame,
    labelled: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    """Mean level of each cluster in each calendar year."""
    if frame is None or frame.empty or labelled is None or labelled.empty:
        return pd.DataFrame()

    rows = []
    for name, grp in labelled.groupby("Cluster name", sort=False):
        colour = grp["Colour"].iloc[0] if "Colour" in grp.columns else None
        if mode == "sites" and "Well" in grp.columns:
            wells = [w for w in grp["Well"] if w in frame.columns]
            if not wells:
                continue
            series = frame[wells].mean(axis=1).dropna()
            for year, year_series in series.groupby(series.index.year):
                rows.append(
                    {
                        "Cluster": str(name),
                        "Year": int(year),
                        "Mean level (m)": round(float(year_series.mean()), 3),
                        "Wells": ", ".join(wells),
                        "Colour": colour,
                    }
                )
            continue

        if "Year" not in grp.columns:
            continue
        for year, year_grp in grp.groupby("Year"):
            if pd.isna(year):
                continue
            wells = (
                ", ".join(sorted({str(w) for w in year_grp["Well"].dropna()}))
                if "Well" in year_grp.columns
                else ""
            )
            level = (
                float(year_grp["Mean level (m)"].mean())
                if "Mean level (m)" in year_grp.columns
                else float("nan")
            )
            rows.append(
                {
                    "Cluster": str(name),
                    "Year": int(year),
                    "Mean level (m)": None if pd.isna(level) else round(level, 3),
                    "Wells": wells,
                    "Colour": colour,
                }
            )

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(["Year", "Cluster"])
        .reset_index(drop=True)
    )


def insight_table(
    labelled: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    mode: str,
    method_label: str,
    silhouette: Optional[float],
) -> pd.DataFrame:
    """Short professional insight rows."""
    rows = []
    if summary.empty:
        return pd.DataFrame(columns=["Insight", "Detail"])

    ranked = summary[summary["Cluster"] != "Noise"].sort_values(
        "Mean level (m)", ascending=False
    )
    if not ranked.empty:
        high = ranked.iloc[0]
        low = ranked.iloc[-1]
        rows.append(
            {
                "Insight": "Highest-level group",
                "Detail": (
                    f"{high['Cluster']} — mean {high['Mean level (m)']:.3f} m, "
                    f"peak {high['Peak month']}, dominant season {high['Dominant season']}."
                ),
            }
        )
        if len(ranked) > 1:
            rows.append(
                {
                    "Insight": "Lowest-level group",
                    "Detail": (
                        f"{low['Cluster']} — mean {low['Mean level (m)']:.3f} m, "
                        f"peak {low['Peak month']}, dominant season {low['Dominant season']}."
                    ),
                }
            )
        spread = float(high["Mean level (m)"] - low["Mean level (m)"])
        rows.append(
            {
                "Insight": "Level contrast",
                "Detail": f"Mean difference between highest and lowest groups is {spread:.3f} m.",
            }
        )

    if "Peak month" in labelled.columns:
        peak_counts = labelled["Peak month"].dropna().value_counts()
        if not peak_counts.empty:
            top = int(peak_counts.iloc[0])
            unit = {
                "sites": "sites",
                "years": "years",
                "site_years": "site–years",
                "months": "months",
                "season_years": "season–years",
                "daily": "days",
            }.get(mode, "items")
            if top > 1:
                leaders = [
                    str(name) for name, count in peak_counts.items() if int(count) == top
                ]
                detail = ", ".join(f"{name} ({top} {unit})" for name in leaders)
            else:
                peaks = [str(name) for name in peak_counts.index]
                detail = "Each peak falls in a different month and year: " + ", ".join(peaks)
            rows.append(
                {
                    "Insight": "Most common peak month",
                    "Detail": detail + ".",
                }
            )

    if silhouette is not None:
        quality = (
            "clear separation"
            if silhouette >= 0.50
            else ("moderate separation" if silhouette >= 0.25 else "weak separation")
        )
        rows.append(
            {
                "Insight": "Cluster quality",
                "Detail": f"Silhouette {silhouette:.3f} ({quality}) using {method_label}.",
            }
        )
    else:
        rows.append(
            {
                "Insight": "Cluster quality",
                "Detail": f"{method_label} finished; silhouette is not defined for this partition.",
            }
        )

    n_noise = int((labelled["Cluster"] < 0).sum()) if "Cluster" in labelled.columns else 0
    if n_noise:
        rows.append(
            {
                "Insight": "Noise / outliers",
                "Detail": f"{n_noise} items were labelled as noise by the density method.",
            }
        )

    unit = {
        "sites": "sites",
        "years": "years",
        "site_years": "site–years",
        "months": "month records",
        "season_years": "season–years",
        "daily": "daily records",
    }.get(mode, "items")
    rows.append(
        {
            "Insight": "What was grouped",
            "Detail": f"{len(labelled)} {unit} were assigned to clusters.",
        }
    )
    return pd.DataFrame(rows)
