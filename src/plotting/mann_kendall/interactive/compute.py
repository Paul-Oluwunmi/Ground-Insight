"""
In-memory Mann-Kendall compute for the interactive Dash app.

Reuses the same batch helpers and pymannkendall path — no rewritten maths.
Returns DataFrames with the same columns as batch CSVs.
All methods support All wells (default); results are stacked with a Well column.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.plotting.mann_kendall.analysis.duration_low_flow import (
    calculate_percentile_low_flow_metrics,
    calculate_yearly_max_duration_metrics,
)
from src.plotting.mann_kendall.analysis.hydrological_year import (
    calculate_hydrological_year_statistics,
    calculate_hydrological_year_statistics_rolling,
)
from src.plotting.mann_kendall.analysis.seasonal import (
    perform_comprehensive_seasonal_analysis,
)
from src.plotting.mann_kendall.analysis.time_evolution import (
    calculate_simple_time_evolution_analysis,
)
from src.plotting.mann_kendall.analysis.yearly_statistics import (
    calculate_yearly_water_level_statistics,
)
from src.plotting.mann_kendall.batch_analysis import run_mann_kendall_analysis
from src.plotting.mann_kendall.constants import (
    ALPHA_LEVEL,
    IGNORE_ZERO_VALUES_IN_TREND,
    RESAMPLE_FREQUENCY,
    ROLLING_WINDOW_SIZE,
    TIME_EVOLUTION_OVERLAP,
    TIME_EVOLUTION_STEP_SIZE,
    TIME_EVOLUTION_WINDOW_SIZE,
    USE_ROLLING_MEAN,
)
from src.plotting.mann_kendall.utils import (
    convert_slope_to_mm_per_year,
    ensure_datetime_index,
    generate_well_display_name,
)

from .mk_extended import sen_slope_table, variant_mk_table

METHOD_OPTIONS = [
    {"label": "All analyses", "value": "all"},
    {"label": "Original Mann-Kendall", "value": "original"},
    {"label": "Hamed–Rao Mann-Kendall", "value": "hamed_rao"},
    {"label": "Yue–Wang Mann-Kendall", "value": "yue_wang"},
    {"label": "Sen’s slope", "value": "sen_slope"},
    {"label": "Seasonal Mann-Kendall", "value": "seasonal"},
    {"label": "Hydrological year", "value": "hydro_year"},
    {"label": "Yearly water-level statistics", "value": "yearly_stats"},
    {"label": "Time evolution", "value": "time_evolution"},
    {"label": "Duration & low flow", "value": "duration_low_flow"},
]

ALL_WELLS = "__all__"
DEFAULT_METHOD = "all"

# Defaults match batch config.txt / constants.py
DEFAULT_USE_ROLLING_MEAN = bool(USE_ROLLING_MEAN)
DEFAULT_ROLLING_WINDOW = int(ROLLING_WINDOW_SIZE)
DEFAULT_ALPHA = float(ALPHA_LEVEL)
DEFAULT_RESAMPLE = str(RESAMPLE_FREQUENCY or "D")
DEFAULT_TE_WINDOW = int(TIME_EVOLUTION_WINDOW_SIZE)
DEFAULT_TE_STEP = int(TIME_EVOLUTION_STEP_SIZE)
DEFAULT_TE_OVERLAP = bool(TIME_EVOLUTION_OVERLAP)
DEFAULT_IGNORE_ZEROS = bool(IGNORE_ZERO_VALUES_IN_TREND)

# Full seasonal suite — same keys as batch All_Wells_Combined CSVs
_SEASONAL_TABLE_KEYS = (
    ("monthly_all_years", "Monthly — all years"),
    ("nz_seasons_all_years", "NZ seasons — all years"),
    ("monthly_individual", "Monthly — individual month-years"),
    ("seasonal_individual", "NZ seasons — individual season-years"),
    ("monthly_by_year", "Monthly — by year"),
    ("nz_seasons_by_year", "NZ seasons — by year"),
    ("individual_years", "Individual years"),
    ("decade_windows", "Decade windows"),
    ("temporal_pairwise_monthly", "Monthly pairwise (year vs year)"),
    ("temporal_pairwise_season", "Seasonal pairwise (year vs year)"),
)

_SINGLE_METHODS = (
    "original",
    "hamed_rao",
    "yue_wang",
    "sen_slope",
    "seasonal",
    "hydro_year",
    "yearly_stats",
    "time_evolution",
    "duration_low_flow",
)


def frame_with_zeros_handled(
    frame: pd.DataFrame, wells: List[str], ignore_zeros: bool
) -> pd.DataFrame:
    """Replace zeros with NaN when ignore_zeros is on (matches batch config behaviour)."""
    if not ignore_zeros:
        return frame
    out = frame.copy()
    for well in wells:
        if well in out.columns:
            out.loc[out[well] == 0, well] = pd.NA
    return out


def prepare_frame(data) -> pd.DataFrame:
    """Ensure a datetime-indexed DataFrame suitable for MK helpers."""
    if data is None:
        return pd.DataFrame()
    if hasattr(data, "to_pandas"):
        data = data.to_pandas()
    frame = ensure_datetime_index(data)
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Data must have a datetime index or a DateTime column.")
    return frame.sort_index()


def well_series(frame: pd.DataFrame, well: str) -> pd.Series:
    """Raw observed levels for plotting (not smoothed)."""
    if well not in frame.columns:
        raise ValueError(f"Well not found: {well}")
    series = frame[well].dropna()
    series.name = well
    return series


def resampled_series(
    frame: pd.DataFrame, well: str, resample_freq: Optional[str] = None
) -> pd.Series:
    """Series resampled like batch (default daily) for seasonal breakdowns."""
    series = well_series(frame, well)
    freq = resample_freq or DEFAULT_RESAMPLE
    if not isinstance(series.index, pd.DatetimeIndex):
        return series
    out = series.resample(freq).mean().dropna()
    out.name = well
    return out


def resolve_wells(
    well: Optional[str], well_columns: List[str]
) -> Tuple[List[str], bool]:
    """Return (wells_to_run, is_all_wells)."""
    if well in (None, ALL_WELLS):
        wells = list(well_columns)
        if not wells:
            raise ValueError("No wells available.")
        return wells, True
    return [well], False


def _fmt_date(value) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value) if value is not None else "N/A"


def _with_well(df: pd.DataFrame, display: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()
    out = df.copy()
    if "Well" in out.columns:
        out["Well"] = display
        cols = ["Well"] + [c for c in out.columns if c != "Well"]
        return out[cols]
    out.insert(0, "Well", display)
    return out


def _concat(frames: List[pd.DataFrame]) -> pd.DataFrame:
    nonempty = [f for f in frames if f is not None and not f.empty]
    if not nonempty:
        return pd.DataFrame()
    return pd.concat(nonempty, ignore_index=True)


def _merge_table_dicts(
    collected: List[Dict[str, pd.DataFrame]],
) -> Dict[str, pd.DataFrame]:
    keys: List[str] = []
    seen = set()
    for block in collected:
        for key in block:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return {
        key: _concat([block.get(key, pd.DataFrame()) for block in collected])
        for key in keys
    }


def original_mk_table(
    frame: pd.DataFrame,
    well_columns: List[str],
    mapping_dict: Optional[dict] = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    resample_freq: str = DEFAULT_RESAMPLE,
    use_rolling_mean: bool = DEFAULT_USE_ROLLING_MEAN,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Same columns as batch ``basic_mk_analysis.csv`` (pymannkendall via batch helper)."""
    results = run_mann_kendall_analysis(
        frame,
        well_columns,
        analysis_type="original",
        batch_mode=False,
        alpha=alpha,
        resample_freq=resample_freq,
        use_rolling_mean=use_rolling_mean,
        rolling_window=rolling_window,
    )
    if not results or "error" in results:
        err = (results or {}).get("error", "No results")
        return pd.DataFrame([{"Well": "—", "Error Message": err}])

    rows = []
    for well_name, well_results in results.items():
        if not isinstance(well_results, dict):
            continue
        has_error = "error" in well_results
        rows.append(
            {
                "Well": generate_well_display_name(well_name, mapping_dict),
                "Trend": well_results.get(
                    "trend", "error" if has_error else "N/A"
                ),
                "P-value": well_results.get(
                    "p_value", "n/a" if has_error else "N/A"
                ),
                "Tau": well_results.get("tau", "n/a" if has_error else "N/A"),
                "Z-score": well_results.get(
                    "z_score", "n/a" if has_error else "N/A"
                ),
                "Slope (m/day)": well_results.get(
                    "slope", "n/a" if has_error else "N/A"
                ),
                "Slope (mm/year)": (
                    well_results.get("slope_mm_year")
                    if well_results.get("slope_mm_year") is not None
                    else convert_slope_to_mm_per_year(
                        well_results.get("slope"), resample_freq
                    )
                ),
                "Interpretation": well_results.get(
                    "interpretation",
                    well_results.get(
                        "trend",
                        "Test execution failed" if has_error else "N/A",
                    ),
                ),
                "N Points": well_results.get("n_points", "N/A"),
                "Original N Points": well_results.get(
                    "original_n_points",
                    well_results.get("n_points", "N/A"),
                ),
                "Rolling Window": well_results.get(
                    "rolling_window",
                    well_results.get(
                        "rolling_window_size",
                        rolling_window if use_rolling_mean else "N/A",
                    ),
                ),
                "Error Message": well_results.get("error", "None"),
                "Mean Level (m)": well_results.get("mean_level", "N/A"),
                "Min Level (m)": well_results.get("min_level", "N/A"),
                "Max Level (m)": well_results.get("max_level", "N/A"),
                "Std Level (m)": well_results.get("std_level", "N/A"),
                "Start Date": _fmt_date(well_results.get("start_date")),
                "End Date": _fmt_date(well_results.get("end_date")),
            }
        )
    return pd.DataFrame(rows)


def seasonal_mk_tables_one(
    frame: pd.DataFrame,
    well: str,
    mapping_dict: Optional[dict] = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    resample_freq: str = DEFAULT_RESAMPLE,
    use_rolling_mean: bool = DEFAULT_USE_ROLLING_MEAN,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> Dict[str, pd.DataFrame]:
    """Overall seasonal MK plus seasonal subtype tables for one well."""
    series = resampled_series(frame, well, resample_freq)
    display = generate_well_display_name(well, mapping_dict)

    overall = run_mann_kendall_analysis(
        frame,
        [well],
        analysis_type="seasonal",
        batch_mode=False,
        alpha=alpha,
        resample_freq=resample_freq,
        use_rolling_mean=use_rolling_mean,
        rolling_window=rolling_window,
    )
    well_result = (overall or {}).get(well, {})
    overall_df = pd.DataFrame(
        [
            {
                "Well": display,
                "Trend": well_result.get("trend", "N/A"),
                "P-value": well_result.get("p_value", "N/A"),
                "Tau": well_result.get("tau", "N/A"),
                "Z-score": well_result.get("z_score", "N/A"),
                "Slope (m/day)": well_result.get("slope", "N/A"),
                "Interpretation": well_result.get(
                    "interpretation", well_result.get("trend", "N/A")
                ),
                "N Points": well_result.get("n_points", len(series)),
                "Error Message": well_result.get("error", "None"),
            }
        ]
    )

    tables: Dict[str, pd.DataFrame] = {"Overall seasonal MK": overall_df}
    if "error" in well_result:
        return tables

    detailed = perform_comprehensive_seasonal_analysis(series, alpha=alpha)
    for key, title in _SEASONAL_TABLE_KEYS:
        rows = detailed.get(key) or []
        tables[title] = _with_well(
            pd.DataFrame(rows) if rows else pd.DataFrame(), display
        )
    return tables


def hydrological_year_tables_one(
    frame: pd.DataFrame,
    well: str,
    mapping_dict: Optional[dict] = None,
    *,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> Dict[str, pd.DataFrame]:
    series = well_series(frame, well)
    display = generate_well_display_name(well, mapping_dict)
    raw = calculate_hydrological_year_statistics(
        series, well, mapping_dict=mapping_dict, include_well_column=True
    )
    rolling = calculate_hydrological_year_statistics_rolling(
        series,
        well,
        mapping_dict=mapping_dict,
        include_well_column=True,
        rolling_window=rolling_window,
    )
    raw_df = pd.DataFrame(raw) if raw else pd.DataFrame()
    roll_df = pd.DataFrame(rolling) if rolling else pd.DataFrame()
    if not raw_df.empty and "Well" not in raw_df.columns:
        raw_df = _with_well(raw_df, display)
    if not roll_df.empty and "Well" not in roll_df.columns:
        roll_df = _with_well(roll_df, display)
    return {
        "Hydrological year (raw)": raw_df,
        "Hydrological year (rolling mean)": roll_df,
    }


def yearly_stats_table_one(
    frame: pd.DataFrame,
    well: str,
    mapping_dict: Optional[dict] = None,
) -> pd.DataFrame:
    series = well_series(frame, well)
    display = generate_well_display_name(well, mapping_dict)
    result = calculate_yearly_water_level_statistics(series)
    if not result or "error" in result:
        return pd.DataFrame(
            [
                {
                    "Well": display,
                    "Error": (result or {}).get("error", "No yearly statistics"),
                }
            ]
        )
    rows = result.get("yearly_stats") or []
    out = []
    for row in rows:
        out.append(
            {
                "Well": display,
                "Year": row.get("year"),
                "Season": row.get("season"),
                "Maximum_Level_m": row.get("max_level_m"),
                "Minimum_Level_m": row.get("min_level_m"),
                "Mean_Level_m": row.get("mean_level_m"),
                "Overall_Max_Level_m": row.get("Overall_Max_Level_m", ""),
                "Overall_Max_Season": row.get("Overall_Max_Season", ""),
                "Overall_Min_Level_m": row.get("Overall_Min_Level_m", ""),
                "Overall_Min_Season": row.get("Overall_Min_Season", ""),
            }
        )
    return pd.DataFrame(out)


def time_evolution_table_one(
    frame: pd.DataFrame,
    well: str,
    mapping_dict: Optional[dict] = None,
    *,
    te_window: int = DEFAULT_TE_WINDOW,
    te_step: int = DEFAULT_TE_STEP,
    te_overlap: bool = DEFAULT_TE_OVERLAP,
) -> pd.DataFrame:
    series = well_series(frame, well)
    display = generate_well_display_name(well, mapping_dict)
    result = calculate_simple_time_evolution_analysis(
        series,
        rolling_window=te_window,
        step_size=te_step,
        overlap=te_overlap,
    )
    if not result or "error" in result:
        return pd.DataFrame(
            [
                {
                    "Well": display,
                    "Error": (result or {}).get(
                        "error", "No time-evolution results"
                    ),
                }
            ]
        )
    windows = result.get("windows") or []
    if not windows:
        return pd.DataFrame()
    return _with_well(pd.DataFrame(windows), display)


def duration_low_flow_tables_one(
    frame: pd.DataFrame,
    well: str,
    mapping_dict: Optional[dict] = None,
    *,
    resample_freq: str = DEFAULT_RESAMPLE,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> Dict[str, pd.DataFrame]:
    """Duration + low-flow tables from the same batch analysis helpers."""
    series = resampled_series(frame, well, resample_freq)
    display = generate_well_display_name(well, mapping_dict)

    duration = calculate_yearly_max_duration_metrics(
        series, resampling_freq=resample_freq, rolling_window=rolling_window
    )
    low = calculate_percentile_low_flow_metrics(
        series, resampling_freq=resample_freq, rolling_window=rolling_window
    )

    summary = pd.DataFrame(
        [
            {
                "Well": display,
                "Total Days Declining Per Year": duration.get(
                    "total_days_declining_per_year", "N/A"
                ),
                "Total Days Rising Per Year": duration.get(
                    "total_days_rising_per_year", "N/A"
                ),
                "Maximum Declining Duration": duration.get(
                    "avg_max_declining_duration", "N/A"
                ),
                "Minimum Declining Duration": duration.get(
                    "avg_min_declining_duration", "N/A"
                ),
                "Maximum Rising Duration": duration.get(
                    "avg_max_rising_duration", "N/A"
                ),
                "Minimum Rising Duration": duration.get(
                    "avg_min_rising_duration", "N/A"
                ),
                "Years Analysed": duration.get("years_analysed", "N/A"),
                "Adaptive Threshold": duration.get(
                    "adaptive_threshold_used", "N/A"
                ),
            }
        ]
    )

    yearly_rows = []
    years = sorted(
        set(duration.get("yearly_declining_periods", {}).keys())
        | set(duration.get("yearly_rising_periods", {}).keys())
    )
    for year in years:
        dec = duration.get("yearly_declining_periods", {}).get(year, [])
        ris = duration.get("yearly_rising_periods", {}).get(year, [])
        yearly_rows.append(
            {
                "Well": display,
                "Year": year,
                "Total Declining (days)": sum(
                    p.get("duration_days", 0) for p in dec
                ),
                "Total Rising (days)": sum(p.get("duration_days", 0) for p in ris),
                "Declining Periods": len(dec),
                "Rising Periods": len(ris),
            }
        )

    declining_rows = []
    for year, periods in (duration.get("yearly_declining_periods") or {}).items():
        for period in periods:
            declining_rows.append(
                {
                    "Well": display,
                    "Year": year,
                    "Start Date": period.get("start_date"),
                    "End Date": period.get("end_date"),
                    "Duration (Days)": period.get("duration_days"),
                }
            )

    rising_rows = []
    for year, periods in (duration.get("yearly_rising_periods") or {}).items():
        for period in periods:
            rising_rows.append(
                {
                    "Well": display,
                    "Year": year,
                    "Start Date": period.get("start_date"),
                    "End Date": period.get("end_date"),
                    "Duration (Days)": period.get("duration_days"),
                }
            )

    low_summary = pd.DataFrame(
        [
            {
                "Well": display,
                "10th Percentile": low.get("percentile_10th", "N/A"),
                "5th Percentile": low.get("percentile_5th", "N/A"),
                "Days Below 10th / Year": low.get(
                    "total_days_below_10th_per_year", "N/A"
                ),
                "Days Below 5th / Year": low.get(
                    "total_days_below_5th_per_year", "N/A"
                ),
            }
        ]
    )

    p10_rows = []
    for year, periods in (low.get("yearly_low_flow_periods_10th") or {}).items():
        for period in periods:
            p10_rows.append(
                {
                    "Well": display,
                    "Year": year,
                    "Start Date": period.get("start_date"),
                    "End Date": period.get("end_date"),
                    "Duration (Days)": period.get("duration_days"),
                    "Mean Level (m)": period.get("mean_level"),
                    "Threshold": "10th",
                }
            )

    p5_rows = []
    for year, periods in (low.get("yearly_low_flow_periods_5th") or {}).items():
        for period in periods:
            p5_rows.append(
                {
                    "Well": display,
                    "Year": year,
                    "Start Date": period.get("start_date"),
                    "End Date": period.get("end_date"),
                    "Duration (Days)": period.get("duration_days"),
                    "Mean Level (m)": period.get("mean_level"),
                    "Threshold": "5th",
                }
            )

    return {
        "Duration summary": summary,
        "Duration yearly breakdown": pd.DataFrame(yearly_rows),
        "Declining periods": pd.DataFrame(declining_rows),
        "Rising periods": pd.DataFrame(rising_rows),
        "Low-flow summary": low_summary,
        "Low-flow periods (10th percentile)": pd.DataFrame(p10_rows),
        "Low-flow periods (5th percentile)": pd.DataFrame(p5_rows),
    }


def _run_single_method(
    method: str,
    frame: pd.DataFrame,
    wells: List[str],
    mapping_dict: Optional[dict],
    *,
    alpha: float,
    resample_freq: str,
    use_rolling_mean: bool,
    rolling_window: int,
    ignore_zeros: bool = DEFAULT_IGNORE_ZEROS,
    te_window: int = DEFAULT_TE_WINDOW,
    te_step: int = DEFAULT_TE_STEP,
    te_overlap: bool = DEFAULT_TE_OVERLAP,
) -> Dict[str, pd.DataFrame]:
    work = frame_with_zeros_handled(frame, wells, ignore_zeros)

    if method == "original":
        return {
            "Original Mann-Kendall": original_mk_table(
                work,
                wells,
                mapping_dict,
                alpha=alpha,
                resample_freq=resample_freq,
                use_rolling_mean=use_rolling_mean,
                rolling_window=rolling_window,
            )
        }

    if method in {"hamed_rao", "yue_wang"}:
        title = (
            "Hamed–Rao Mann-Kendall"
            if method == "hamed_rao"
            else "Yue–Wang Mann-Kendall"
        )
        return {
            title: variant_mk_table(
                work,
                wells,
                method,
                mapping_dict,
                alpha=alpha,
                resample_freq=resample_freq,
                use_rolling_mean=use_rolling_mean,
                rolling_window=rolling_window,
                ignore_zeros=False,  # already applied on frame
            )
        }

    if method == "sen_slope":
        return {
            "Sen’s slope": sen_slope_table(
                work,
                wells,
                mapping_dict,
                resample_freq=resample_freq,
                use_rolling_mean=use_rolling_mean,
                rolling_window=rolling_window,
                ignore_zeros=False,
            )
        }

    if method == "seasonal":
        return _merge_table_dicts(
            [
                seasonal_mk_tables_one(
                    work,
                    w,
                    mapping_dict,
                    alpha=alpha,
                    resample_freq=resample_freq,
                    use_rolling_mean=use_rolling_mean,
                    rolling_window=rolling_window,
                )
                for w in wells
            ]
        )

    if method == "hydro_year":
        return _merge_table_dicts(
            [
                hydrological_year_tables_one(
                    work, w, mapping_dict, rolling_window=rolling_window
                )
                for w in wells
            ]
        )

    if method == "yearly_stats":
        return {
            "Yearly water-level statistics": _concat(
                [yearly_stats_table_one(work, w, mapping_dict) for w in wells]
            )
        }

    if method == "time_evolution":
        return {
            "Time evolution windows": _concat(
                [
                    time_evolution_table_one(
                        work,
                        w,
                        mapping_dict,
                        te_window=te_window,
                        te_step=te_step,
                        te_overlap=te_overlap,
                    )
                    for w in wells
                ]
            )
        }

    if method == "duration_low_flow":
        return _merge_table_dicts(
            [
                duration_low_flow_tables_one(
                    work,
                    w,
                    mapping_dict,
                    resample_freq=resample_freq,
                    rolling_window=rolling_window,
                )
                for w in wells
            ]
        )

    raise ValueError(f"Unknown method: {method}")


def run_method(
    method: str,
    frame: pd.DataFrame,
    well: Optional[str],
    well_columns: List[str],
    mapping_dict: Optional[dict] = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    resample_freq: str = DEFAULT_RESAMPLE,
    use_rolling_mean: bool = DEFAULT_USE_ROLLING_MEAN,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
    ignore_zeros: bool = DEFAULT_IGNORE_ZEROS,
    te_window: int = DEFAULT_TE_WINDOW,
    te_step: int = DEFAULT_TE_STEP,
    te_overlap: bool = DEFAULT_TE_OVERLAP,
) -> Tuple[Dict[str, pd.DataFrame], str]:
    """
    Run one interactive method (or the full suite).

    All wells is supported for every method and is the intended default.
    Returns (named_tables, status_message).
    """
    method = method or DEFAULT_METHOD
    wells, is_all = resolve_wells(well, well_columns)
    label = f"{len(wells)} wells" if is_all else wells[0]

    _STATUS = {
        "all": "All analyses",
        "original": "Original Mann-Kendall",
        "hamed_rao": "Hamed–Rao Mann-Kendall",
        "yue_wang": "Yue–Wang Mann-Kendall",
        "sen_slope": "Sen’s slope",
        "seasonal": "Seasonal Mann-Kendall",
        "hydro_year": "Hydrological year",
        "yearly_stats": "Yearly statistics",
        "time_evolution": "Time evolution",
        "duration_low_flow": "Duration & low flow",
    }

    shared = dict(
        alpha=alpha,
        resample_freq=resample_freq,
        use_rolling_mean=use_rolling_mean,
        rolling_window=rolling_window,
        ignore_zeros=ignore_zeros,
        te_window=te_window,
        te_step=te_step,
        te_overlap=te_overlap,
    )

    if method == "all":
        tables: Dict[str, pd.DataFrame] = {}
        for sub in _SINGLE_METHODS:
            block = _run_single_method(
                sub, frame, wells, mapping_dict, **shared
            )
            for title, df in block.items():
                tables[f"{sub} · {title}"] = df
        return tables, f"{_STATUS['all']} · {label}"

    tables = _run_single_method(method, frame, wells, mapping_dict, **shared)
    status = f"{_STATUS.get(method, method)} · {label}"
    return tables, status
