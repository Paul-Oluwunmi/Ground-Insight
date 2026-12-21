"""Build clustering feature matrices for each cluster unit."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import linregress

from src.utils.seasons import get_nz_season_with_color, season_labels

from .constants import MIN_POINTS, MONTH_NAMES


def month_year_label(ts) -> str:
    stamp = pd.Timestamp(ts)
    return f"{stamp.strftime('%B')} {int(stamp.year)}"


def peak_label(series: pd.Series) -> str:
    """Month and year of the highest level in this series."""
    clean = series.dropna()
    if clean.empty:
        return "—"
    return month_year_label(clean.idxmax())


def season_year(ts) -> tuple[str, int]:
    stamp = pd.Timestamp(ts)
    season, _color = get_nz_season_with_color(stamp)
    year = int(stamp.year)
    if stamp.month == 12 and season == "Summer":
        year += 1
    return season, year


def dominant_season_label(series: pd.Series) -> str:
    """NZ season and year with the highest mean level."""
    clean = series.dropna()
    if clean.empty:
        return "—"
    rows = []
    for ts, value in clean.items():
        season, year = season_year(ts)
        rows.append({"season": season, "year": year, "v": float(value)})
    means = pd.DataFrame(rows).groupby(["season", "year"])["v"].mean()
    season, year = means.idxmax()
    return f"{season} {int(year)}"


def _safe_slope(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 3:
        return 0.0
    x = np.arange(len(s), dtype=float)
    y = s.to_numpy(dtype=float)
    try:
        return float(linregress(x, y).slope)
    except ValueError:
        return 0.0


def _month_vector(series: pd.Series) -> np.ndarray:
    monthly = series.groupby(series.index.month).mean()
    vals = np.array([float(monthly.get(m, np.nan)) for m in range(1, 13)], dtype=float)
    if np.all(np.isnan(vals)):
        return np.zeros(12)
    fill = np.nanmean(vals)
    return np.where(np.isnan(vals), fill, vals)


def _season_means(series: pd.Series) -> Dict[str, float]:
    labels = season_labels(series.index)
    tmp = pd.DataFrame({"v": series.to_numpy(dtype=float), "season": labels})
    means = tmp.groupby("season")["v"].mean()
    return {name: float(means.get(name, np.nan)) for name in ("Summer", "Autumn", "Winter", "Spring")}


def site_features(frame: pd.DataFrame, wells: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per well: level stats, season means, peak month, slope."""
    rows = []
    meta_rows = []
    for well in wells:
        series = frame[well].dropna() if well in frame.columns else pd.Series(dtype=float)
        if len(series) < MIN_POINTS:
            continue
        months = _month_vector(series)
        seasons = _season_means(series)
        low_month = int(np.nanargmin(months) + 1)
        row = {
            "mean": float(series.mean()),
            "std": float(series.std()) if len(series) > 1 else 0.0,
            "p10": float(series.quantile(0.10)),
            "p90": float(series.quantile(0.90)),
            "range": float(series.max() - series.min()),
            "slope": _safe_slope(series),
            "summer": seasons["Summer"],
            "autumn": seasons["Autumn"],
            "winter": seasons["Winter"],
            "spring": seasons["Spring"],
        }
        for i, val in enumerate(months, start=1):
            row[f"m{i:02d}"] = float(val)
        rows.append(row)
        meta_rows.append(
            {
                "Item": well,
                "Well": well,
                "N": int(series.shape[0]),
                "Mean level (m)": float(series.mean()),
                "Min level (m)": float(series.min()),
                "Max level (m)": float(series.max()),
                "Peak month": peak_label(series),
                "Low month": MONTH_NAMES[low_month - 1],
                "Dominant season": dominant_season_label(series),
            }
        )
    features = pd.DataFrame(rows)
    meta = pd.DataFrame(meta_rows)
    return features, meta


def year_features(
    frame: pd.DataFrame, well: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per calendar year for a single site (monthly shape)."""
    series = frame[well].dropna()
    rows = []
    meta_rows = []
    for year, grp in series.groupby(series.index.year):
        if grp.shape[0] < MIN_POINTS:
            continue
        months = _month_vector(grp)
        # Shape cluster: demean so years group by seasonal pattern, keep mean as a feature.
        shape = months - np.nanmean(months)
        row = {
            "mean": float(grp.mean()),
            "std": float(grp.std()) if len(grp) > 1 else 0.0,
            "range": float(grp.max() - grp.min()),
            **{f"shape{i:02d}": float(shape[i - 1]) for i in range(1, 13)},
        }
        rows.append(row)
        meta_rows.append(
            {
                "Item": str(int(year)),
                "Well": well,
                "Year": int(year),
                "N": int(grp.shape[0]),
                "Mean level (m)": float(grp.mean()),
                "Min level (m)": float(grp.min()),
                "Max level (m)": float(grp.max()),
                "Peak month": peak_label(grp),
                "Dominant season": dominant_season_label(grp),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def site_year_features(
    frame: pd.DataFrame, wells: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per well × year."""
    rows = []
    meta_rows = []
    for well in wells:
        if well not in frame.columns:
            continue
        series = frame[well].dropna()
        for year, grp in series.groupby(series.index.year):
            if grp.shape[0] < MIN_POINTS:
                continue
            months = _month_vector(grp)
            shape = months - np.nanmean(months)
            row = {
                "mean": float(grp.mean()),
                "std": float(grp.std()) if len(grp) > 1 else 0.0,
                "range": float(grp.max() - grp.min()),
                **{f"shape{i:02d}": float(shape[i - 1]) for i in range(1, 13)},
            }
            rows.append(row)
            meta_rows.append(
                {
                    "Item": f"{well} · {int(year)}",
                    "Well": well,
                    "Year": int(year),
                    "N": int(grp.shape[0]),
                    "Mean level (m)": float(grp.mean()),
                    "Min level (m)": float(grp.min()),
                    "Max level (m)": float(grp.max()),
                    "Peak month": peak_label(grp),
                    "Dominant season": dominant_season_label(grp),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def month_features(
    frame: pd.DataFrame, wells: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per well × year × month."""
    rows = []
    meta_rows = []
    for well in wells:
        if well not in frame.columns:
            continue
        series = frame[well].dropna()
        grouped = series.groupby([series.index.year, series.index.month])
        for (year, month), grp in grouped:
            if grp.shape[0] < MIN_POINTS:
                continue
            season = get_nz_season_with_color(pd.Timestamp(year=int(year), month=int(month), day=15))[0]
            angle = 2 * np.pi * (int(month) - 1) / 12.0
            row = {
                "mean": float(grp.mean()),
                "std": float(grp.std()) if len(grp) > 1 else 0.0,
                "min": float(grp.min()),
                "max": float(grp.max()),
                "month_sin": float(np.sin(angle)),
                "month_cos": float(np.cos(angle)),
            }
            rows.append(row)
            meta_rows.append(
                {
                    "Item": f"{well} · {int(year)}-{int(month):02d}",
                    "Well": well,
                    "Year": int(year),
                    "Month": MONTH_NAMES[int(month) - 1],
                    "Season": season,
                    "N": int(grp.shape[0]),
                    "Mean level (m)": float(grp.mean()),
                    "Min level (m)": float(grp.min()),
                    "Max level (m)": float(grp.max()),
                    "Peak month": month_year_label(pd.Timestamp(year=int(year), month=int(month), day=15)),
                    "Dominant season": f"{season} {int(year)}",
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def season_year_features(
    frame: pd.DataFrame, wells: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per well × NZ season × year."""
    rows = []
    meta_rows = []
    for well in wells:
        if well not in frame.columns:
            continue
        series = frame[well].dropna()
        seasons = season_labels(series.index)
        tmp = pd.DataFrame(
            {"v": series.to_numpy(dtype=float), "season": seasons, "year": series.index.year},
            index=series.index,
        )
        # NZ summer spans Dec–Feb: assign Dec to the following summer year so a season-year is contiguous.
        tmp["season_year"] = tmp["year"]
        dec = (tmp.index.month == 12) & (tmp["season"] == "Summer")
        tmp.loc[dec, "season_year"] = tmp.loc[dec, "year"] + 1
        for (season, year), grp in tmp.groupby(["season", "season_year"]):
            if grp.shape[0] < MIN_POINTS:
                continue
            vals = grp["v"]
            row = {
                "mean": float(vals.mean()),
                "std": float(vals.std()) if len(vals) > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
                "range": float(vals.max() - vals.min()),
            }
            rows.append(row)
            meta_rows.append(
                {
                    "Item": f"{well} · {season} {int(year)}",
                    "Well": well,
                    "Year": int(year),
                    "Season": season,
                    "N": int(vals.shape[0]),
                    "Mean level (m)": float(vals.mean()),
                    "Min level (m)": float(vals.min()),
                    "Max level (m)": float(vals.max()),
                    "Peak month": peak_label(vals),
                    "Dominant season": f"{season} {int(year)}",
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def daily_features(
    frame: pd.DataFrame,
    wells: Sequence[str],
    *,
    use_rainfall: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """One row per well × timestamp. Levels are z-scored within each well."""
    rows = []
    meta_rows = []
    rain = frame["mm_Rain"] if use_rainfall and "mm_Rain" in frame.columns else None
    for well in wells:
        if well not in frame.columns:
            continue
        series = frame[well].dropna()
        if series.shape[0] < MIN_POINTS:
            continue
        mu = float(series.mean())
        sd = float(series.std()) if len(series) > 1 else 1.0
        if sd == 0:
            sd = 1.0
        for ts, level in series.items():
            month = int(ts.month)
            doy = int(ts.dayofyear)
            angle_m = 2 * np.pi * (month - 1) / 12.0
            angle_d = 2 * np.pi * (doy - 1) / 365.25
            season = get_nz_season_with_color(ts)[0]
            row = {
                "level_z": (float(level) - mu) / sd,
                "level": float(level),
                "month_sin": float(np.sin(angle_m)),
                "month_cos": float(np.cos(angle_m)),
                "doy_sin": float(np.sin(angle_d)),
                "doy_cos": float(np.cos(angle_d)),
            }
            if rain is not None:
                r = rain.reindex([ts]).iloc[0] if ts in rain.index else np.nan
                row["rain"] = float(r) if pd.notna(r) else 0.0
            rows.append(row)
            meta_rows.append(
                {
                    "Item": f"{well} · {pd.Timestamp(ts).date()}",
                    "Well": well,
                    "Date": pd.Timestamp(ts).date().isoformat(),
                    "Year": int(ts.year),
                    "Month": MONTH_NAMES[month - 1],
                    "Season": season,
                    "Mean level (m)": float(level),
                    "Min level (m)": float(level),
                    "Max level (m)": float(level),
                    "Peak month": month_year_label(ts),
                    "Dominant season": f"{season} {int(pd.Timestamp(ts).year)}",
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(meta_rows)
