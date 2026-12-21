# Ground Insight

A Python toolkit for groundwater level analysis, rainfall relationships, drought indices, forecasting, and interactive visualisation.

## Overview

Ground Insight provides a modular framework for:

- **Data loading** — indexed, long, and wide CSV formats; single file, multi-file folder, and large multi-file datasets
- **Trend analysis** — Interactive and batch Mann-Kendall (original, seasonal, Hamed–Rao, Yue–Wang), Sen’s slope, hydrological year statistics, time evolution, duration & low flow; Excel/CSV export from the interactive app
- **Statistical analysis** — well/time comparison (t-tests, effect size); multivariate tools (Pearson/Spearman/partial correlation, OLS, PCA, feature selection); rainfall–groundwater lag / cross-correlation response
- **Monthly statistics** — seasonal boxplot summaries of groundwater levels by month and year, with customisable percentiles
- **Extreme value analysis** — Block Maxima (GEV) and Peaks Over Threshold (GPD); stationary and non-stationary models; seasonal and drought/flood modes; a complete Bayesian MCMC workflow (priors → `emcee` sampling → convergence diagnostics → posterior predictive checks → credible intervals on return levels)
- **Wavelet analysis** — CWT, DWT, and SWT; wavelet coherence, cross-wavelet and partial coherence; phase analysis; optional confounder adjustment (rainfall, pumping, tide); groundwater–rainfall comparison *(ongoing development)*
- **Drought indices** — SPI / RAI / MRAI (rainfall) and SGI (groundwater) via the [`spei`](https://pypi.org/project/spei/) package; SPI distribution choice; drought-event table and monthly heatmap; colour-coded severity bands and NZ season overlays; works with or without rainfall (SGI always available; rainfall indices need `mm_Rain`)
- **Groundwater forecasting** — persistence and seasonal-naive baselines, AR(1) with optional rainfall, Random Forest; hold-out verification (MAE, RMSE, bias, NSE, KGE); residual prediction intervals; CRPS / Brier / reliability diagrams / lead-time skill vs baselines; rolling-origin backtest; model comparison table; CSV/JSON export; NZ season overlays
- **Environmental data processing** — NetCDF via xarray/netCDF4 (GRIB optional via cfgrib); coordinate detection; temporal resample/alignment; explicit unit conversion; nearest/linear point extraction into Ground-Insight wide tables
- **Anomaly detection** — pick upper/lower threshold methods (Z-Score ±2σ with red bands, Modified Z-Score), Rate-of-Change jumps, and Pettitt change-point; each flag gets an UPPER/LOWER/JUMP badge; pick points via checklist or plot box-select
- **Groundwater clustering** — group sites, years, site–years, months, NZ season–years, or daily records with scikit-learn K-Means, Mini-batch K-Means, hierarchical, Gaussian mixture, DBSCAN, OPTICS, spectral, BIRCH, and mean shift; PCA map, cluster level by year, year–month heatmap, cluster heatmaps, hydrograph; Excel/CSV export
- **Interactive dashboards** — Dash and Plotly visualisations with a shared suite look (Arial, `#2c3e50` text, `#3498db` accent) from `src/utils/dashboard_styles.py`; local `styles.py` files re-export those tokens instead of defining a second theme

## Requirements

- Python 3.8+ (tested with 3.10)
- Dependencies listed in `requirements.txt`

**No manual setup needed:** the first cell of `Gwldd.ipynb` calls `install_requirements()`, which installs everything from `requirements.txt` into the active kernel automatically. Just open the notebook and run the first cell.

To install manually instead (optional):

```bash
pip install -r requirements.txt
```

A standard package install is also available from `pyproject.toml`:

```bash
pip install -e .
```

Development tools for linting and audits:

```bash
pip install -e ".[dev]"
```

Or from Python:

```python
from src.install_packages import install_requirements
install_requirements()
```

## Quick start

### 1. Open the notebook

Start Jupyter in this folder and open `Gwldd.ipynb`:

```bash
cd /path/to/Ground_Insight
jupyter notebook Gwldd.ipynb
```

### 2. Set your paths

In the **PATHS AND SETTINGS** cell in `Gwldd.ipynb`, set `PROJECT_ROOT` to wherever you cloned the repo (or wherever your CSVs live). If you start Jupyter from the project folder, `Path.cwd()` is enough.

**Data are not on GitHub.** After cloning, copy your CSVs into the project (see [`DATA.md`](DATA.md)), then point the filenames below at those files.

```python
from pathlib import Path

PROJECT_ROOT = Path.cwd()  # or Path(r"/path/to/Ground_Insight")

module_path = str(PROJECT_ROOT)
data_folder = str(PROJECT_ROOT)

groundwater_filename = "DunTestData.csv"   # your groundwater CSV name
rainfall_filename = "DunRain.csv"          # optional; set to "None" if unused
mapping_filename = "None"

# Optional modes
use_folder_mode = False
csv_folder_path = str(PROJECT_ROOT / "folder_mode_data")
use_large_dataset_mode = False
large_dataset_path = str(PROJECT_ROOT / "large_dataset")
```

Data folders (`large_dataset`, `folder_mode_data`) are examples and stay **local only**. Their layouts differ: `large_dataset` holds large long-format CSVs (any filenames); `folder_mode_data` holds many per-site CSVs. See **[`DATA.md`](DATA.md)** for structure, column names, and loading modes.

### 3. Run the analysis

Run the notebook cells in order. The main entry point loads data and prompts you to choose a visualisation:

```python
from src.main import main_unified

data, well_columns, mapping_dict, quality_dfs = main_unified(
    use_folder_mode=use_folder_mode,
    csv_folder_path=csv_folder_path,
    rainfall_filename=rainfall_filename,
    mapping_filename=mapping_filename,
    use_large_dataset_mode=use_large_dataset_mode,
    large_dataset_path=large_dataset_path,
    groundwater_filename=groundwater_filename,
    data_folder=data_folder,
    CONVERT_MM_TO_METERS=False,
    REMOVE_DUPLICATES=False,
)
```

Once the data have loaded, choose from the interactive menu (static plots, Julian plot, EVA, wavelets, Interactive or Batch Mann-Kendall, groundwater clustering, drought indices, groundwater forecasting, and more).

### Container launch

The same Ground Insight image runs with Docker, Podman, Apptainer, or Singularity. From this folder:

```bash
python containers/run.py
```

The launcher uses whichever of those tools is installed. The image contains the notebook and Ground Insight source. The launcher mounts the local notebook and data files, so CSV files stay on the machine. Open the notebook at `http://127.0.0.1:8888/notebooks/Gwldd.ipynb`. Docker and Podman also publish the dashboard ports `8050`–`8070` on `127.0.0.1`. Apptainer and Singularity use the same definition file, `containers/ground-insight.def`.

## Project layout

```
Ground_Insight/
├── src/
│   ├── data_loading/              # Loaders, format detection, unit conversion
│   ├── environmental_data/        # NetCDF/GRIB → xarray; point extract + Dash UI
│   ├── verification/              # reusable CRPS / Brier / reliability / skill
│   ├── multivariate/              # reusable correlation / regression / PCA
│   ├── hydrology/                 # rainfall–GW lag / response helpers
│   ├── changepoint/               # Pettitt / CUSUM regime-shift detectors
│   ├── sampling/                  # bootstrap / block-bootstrap helpers
│   ├── session/                   # in-memory workspace (Env → analysis handoff)
│   ├── plotting/
│   │   ├── mann_kendall/          # Trend analysis: interactive Dash + batch exports
│   │   │   ├── interactive/
│   │   │   └── Batch_Mann_Kendall/
│   │   ├── extreme_value_analysis/    # Block Maxima (GEV)
│   │   ├── extreme_value_analysis_pot/  # Peaks Over Threshold (GPD)
│   │   ├── wavelet_analysis/      # Wavelet dashboards
│   │   ├── drought_indices/       # SPI / SGI / RAI modular drought package (spei)
│   │   ├── forecasting/           # modular groundwater forecast + verification
│   │   ├── clustering/            # site / year / season / daily clustering dashboard
│   │   ├── anomaly_detection/     # standalone outlier / change detection
│   │   ├── statistics/            # Monthly statistics
│   │   ├── statistical_tests/
│   │   ├── julian_plot/
│   │   ├── overlay/
│   │   ├── static_plots/
│   │   └── subplot/
│   ├── utils/                     # Shared helpers (Dash suite styles, NZ seasons)
│   ├── main.py                    # main_unified() and visualisation menu
│   └── install_packages.py
├── large_dataset/                 # Local only (not in repo); large long-format CSVs
├── folder_mode_data/              # Local only; many per-site CSVs
├── Gwldd.ipynb                    # Main workflow notebook
├── Dockerfile                     # Docker image
├── Containerfile                  # Podman image
├── containers/                    # Apptainer/Singularity definition and launcher
├── requirements.txt
├── pyproject.toml                 # Package metadata and editable install
├── .github/                       # CI workflow and Dependabot
└── README.md
```

## Continuous integration

Pushes and pull requests run `.github/workflows/ci.yml`. That workflow installs the package, runs the check scripts in `tests/`, checks for undefined names, runs a high-severity Bandit scan, audits dependencies, scans for secrets, builds the Docker image, and scans the image with Trivy. The image build upgrades Debian packages and Python packaging tools first. `.trivyignore.yaml` lists Pillow and soupsieve findings whose fixed releases need Python 3.11+, which this Python 3.10 toolkit cannot install yet, plus the pip vendor SBOM false positive for setuptools.

## Data loading modes

| Mode | When to use | Key inputs |
|------|-------------|------------|
| **Single file** | One groundwater CSV (+ optional rainfall) | `groundwater_filename`, `data_folder` |
| **Folder** | Many well CSVs in one directory | `use_folder_mode=True`, `csv_folder_path` |
| **Large dataset** | Multi-file long-format layout (any CSV names) | `use_large_dataset_mode=True`, `large_dataset_path` |

Groundwater CSVs should include a `DateTime` column. Rainfall files use `DateTime` and `mm_Rain`.

## Analysis modules

### Mann-Kendall (`src/plotting/mann_kendall/`)

Shared settings live in `src/plotting/mann_kendall/config.txt` (rolling mean, window, α, resample frequency, ignore zeros, time-evolution window/step). Defaults match the Interactive controls and the Batch runner.

```
USE_ROLLING_MEAN = True
ROLLING_WINDOW_SIZE = 7
ALPHA_LEVEL = 0.05
RESAMPLE_FREQUENCY = D
IGNORE_ZERO_VALUES_IN_TREND = False
```

**Interactive** (`src/plotting/mann_kendall/interactive/` · menu **11**) — Dash app for on-screen tables (modest well counts). Methods: All analyses, Original MK, Hamed–Rao, Yue–Wang, Sen’s slope, Seasonal MK (full seasonal suite), hydrological year, yearly water-level statistics, time evolution, and duration & low flow. The level plot shows raw series, optional rolling mean, NZ season colours, and a Sen’s slope line (mm/year). Results can be saved as styled Excel or CSV (one table or all). Prefer Batch for large multi-file CSV exports.

```python
from src.plotting.mann_kendall.interactive import run_interactive_mann_kendall

run_interactive_mann_kendall(data, well_columns, mapping_dict=mapping_dict)
```

**Batch** (`src/plotting/mann_kendall/Batch_Mann_Kendall/` · menu **12**) — file-based trend exports for large runs: seasonal Mann–Kendall, hydrological year statistics, and combined well CSVs.

```python
from src.plotting.mann_kendall.Batch_Mann_Kendall import (
    run_yearly_water_level_statistics,
    run_hydrological_year_analysis_both_types,
    run_comprehensive_original_mk_batch_analysis_separate_files,
    run_comprehensive_seasonal_mk_batch_analysis_separate_files,
)
```

### Statistical analysis (`src/plotting/statistical_tests/`)

Three tabs in one tool (menu **6**):

- **Well comparison** — independent t-tests across wells/time periods (p-values, t, Cohen’s d, α = 0.05)
- **Multivariate analysis** — Pearson / Spearman / partial correlation, OLS multiple regression, PCA, correlation ranking and forward adj-R² feature selection (`src/multivariate`, reusable). Uses the existing `DateTime` + well (+ optional `mm_Rain`) schema
- **Rainfall–GW response** — lag cross-correlation and cumulative-rainfall association vs `mm_Rain` (`src/hydrology`)

```python
from src.plotting.statistical_tests import run_statistical_analysis

run_statistical_analysis(data, well_columns)
```

**Interactive controls (comparison):** Use the slider to set how many series to compare (1–12). For each series, choose a well, year, and month, then click Generate Statistical Comparison.

**Interactive controls (multivariate):** Select ≥2 variables (wells ± `mm_Rain`), choose a target well and correlation method, then click Run Multivariate Analysis.

**Interactive controls (response):** Choose a well and max lag (days), then click Run Rainfall–GW Response (needs `mm_Rain`).

![Statistical comparison of groundwater levels across three wells in March 2019.](docs/images/hypothesis_test_comparison.png)

<p align="center"><em>Pairwise comparison of groundwater levels at I44_0005, I44_0006, and I44_0007 in March 2019. Annotations report mean difference, Welch-style t, Cohen’s d, and significance. All three contrasts are highly significant; effect sizes separate a huge offset (I44_0005 vs I44_0006) from a smaller but still clear shift (I44_0005 vs I44_0007), the engineering question is magnitude, not only p-values.</em></p>

### Monthly statistics (`src/plotting/statistics/`)

Seasonal boxplot summaries of groundwater levels by month and year, with customisable percentiles. Use this view to separate a real change from ordinary wet/dry season behaviour before trend or hypothesis tests.

**Interactive controls:** On the figure, use the well selector to focus on one site, then toggle years in the legend (including **All Years**) to compare seasonal distributions.

![Monthly groundwater-level distribution by calendar month for monitoring well I44_0005.](docs/images/monthly_statistics_boxplot.png)

<p align="center"><em>Monthly statistics for well I44_0005. Boxplots by calendar month, with years overlaid (here 2019 and 2021), show a repeatable seasonal pattern and year-to-year shifts in median and spread. Outliers flag short dry/wet excursions that matter when interpreting extremes and trends.</em></p>

### Extreme value analysis

```python
from src.plotting.extreme_value_analysis import run_eva_analysis       # Block Maxima (GEV)
from src.plotting.extreme_value_analysis_pot import run_pot_dashboard  # Peaks Over Threshold (GPD)
```

**Interactive controls:** Choose Rainfall or Groundwater, pick a well, set the block and resample periods, then select analysis type, Stationary, Bayesian (Stationary), or Bayesian (Non-Stationary). The time-series and EVA diagnostic plots update from those choices; Bayesian runs also surface corner and posterior-predictive panels when sampling finishes.

Both GEV and GPD models can be fitted by maximum likelihood **or** through a complete Bayesian MCMC workflow, so uncertainty is propagated end-to-end rather than reported as a single point estimate:

1. **Priors + likelihood** — weakly-informative priors on the shape/scale (and a linear trend on scale for non-stationary models), combined with the GEV/GPD log-likelihood.
2. **Sampling** — affine-invariant ensemble MCMC with [`emcee`](https://emcee.readthedocs.io) (32 walkers; 15,000–20,000 steps; burn-in discarded; chains thinned).
3. **Convergence diagnostics** — mean acceptance fraction (target 0.2–0.5) and integrated autocorrelation time, with effective sample sizes reported.
4. **Posterior predictive checks** — replicate datasets simulated from posterior draws; the posterior-predictive ECDF envelope (90% interval) is overlaid on the observed ECDF, and observed summary statistics (mean, variance, 95th percentile, min, max) are compared against their posterior-predictive credible intervals.
5. **Inference outputs** — posterior medians, corner plots of the joint posterior, and return levels with 95% credible intervals (time-varying for non-stationary models).

See `extreme_value_analysis*/bayesian_analysis.py` (sampling + diagnostics) and `extreme_value_analysis*/plotting/ppc_plots.py` (posterior predictive checks).

<img src="docs/images/eva_legend_small.png" width="180" align="right" alt="Shared legend for seasons and return-period classes" />

<p align="center"><em>Legend (right) for the six panels below — seasons, return-period classes, and fitted curves.</em></p>

![Seasonal analysis and probability density of groundwater levels.](docs/images/seasonal_probability_density.png)

<p align="center"><em>Seasonal analysis of block maxima with fitted GEV probability density.</em></p>

![Return level plot and exceedance probability for groundwater levels.](docs/images/return_level_exceedance.png)

<p align="center"><em>Return levels and exceedance probability for groundwater levels (m).</em></p>

![Q-Q and P-P diagnostic plots for the fitted extreme value model.](docs/images/qq_pp_diagnostics.png)

<p align="center"><em>Q–Q and P–P goodness-of-fit checks.</em></p>

![Posterior predictive check for a Bayesian GPD model: the observed exceedance ECDF sits within the 90% posterior-predictive interval.](docs/ppc_example.png)

<p align="center"><em>Posterior predictive check (stationary Bayesian GPD). The observed exceedance ECDF falls within the 90% posterior-predictive interval, indicating the fitted model reproduces the data. Regenerate with <code>python docs/generate_ppc_example.py</code>.</em></p>

### Wavelet analysis (`src/plotting/wavelet_analysis/`)

Interactive dashboard for time–frequency analysis of groundwater and rainfall. Supports continuous (CWT), discrete (DWT), and stationary (SWT) transforms; wavelet coherence, cross-wavelet transform (XWT), and partial wavelet coherence (PWC); phase analysis; and optional removal of confounder effects (rainfall, pumping, tide) before analysis.

> **Note:** Wavelet analysis is under active development. Core functionality is available, but further modularisation, testing, and documentation are in progress.

```python
from src.plotting.wavelet_analysis import run_wavelet_analysis

run_wavelet_analysis(
    data=data,
    well_columns=well_columns,
    rainfall_col="mm_Rain",
    remove_rainfall=False,
    confounder_lags=7,
)
```

**Interactive controls:** Choose data type and well, resample frequency, and date range. Select transform type (CWT / DWT / SWT) and mother wavelet, set period limits and display options, then use overlays (and, where enabled, coherence / cross-wavelet / partial-coherence series) to explore time–frequency structure. Confounder handling is available for partial coherence workflows.

#### Example: tidal signal in a coastal monitoring well

A worked example on hourly groundwater levels from a coastal monitoring well (March–June 2019). The three views build up a complete time–frequency reading of the signal.

![Hourly groundwater level time series with spring–neap shading.](docs/images/gwl_timeseries.png)

*Raw hourly groundwater level. The water table oscillates continuously, and the oscillation amplitude swells and fades on a roughly fortnightly rhythm.*

![Wavelet scalogram showing a persistent ~12.4 h band that pulses every ~2 weeks.](docs/images/scalogram.png)

*CWT scalogram (Morlet). Power concentrates in a ~12.4 h period band — the semi-diurnal tide — that pulses on and off about every two weeks.*

![Global wavelet power spectrum with a single significant peak at 12.33 h.](docs/images/global_spectrum.png)

*Global (time-averaged) wavelet spectrum. A single peak at 12.33 h rises above both the 95% and 99% red-noise confidence levels, confirming a statistically significant semi-diurnal periodicity.*

Together the three views show that the well responds to **semi-diurnal ocean tidal loading** (~12.4 h, M2/S2), with the response amplitude **modulated on the ~14.8-day spring–neap cycle** — strongest at spring tides, weakest at neaps.

### Drought indices (`src/plotting/drought_indices/`)

Interactive drought dashboard built on the [`spei`](https://pypi.org/project/spei/) package, with the same teaching-style colour guides used elsewhere in Ground Insight.

- **SPI** — Standardised Precipitation Index from merged rainfall (`mm_Rain`); choose Gamma / Pearson-III / Fisk / lognormal; reference-period fit (full / first 30 / last 30 years)
- **RAI / MRAI** — Rainfall Anomaly Index and Modified RAI (rainfall only)
- **SGI** — Standardised Groundwater Index from a selected well (works with or without rainfall); same reference-period options
- Timescales: 1 / 3 / 6 / 12 months. All indices are computed on **monthly** values (rainfall totals / mean well level); months with too little data are left missing, never counted as zero rainfall. Gamma, log-normal and log-logistic SPI fits use location = 0 (standard two-parameter fit)
- Monthly year×month heatmap and drought-event table (duration, intensity, severity, class, recovery; gaps break events)
- Severity colour bands, NZ season overlays, and a plain-language interpretation guide
- **SPEI not enabled** yet (needs evaporation/PET data, which Ground Insight does not currently load)

```python
from src.plotting.drought_indices import run_drought_indices

run_drought_indices(data, well_columns)  # Dash app on port 8058
```

**Interactive controls:** Choose SGI, SPI, RAI, or MRAI; well (for SGI); timescale; SPI distribution (SPI only); and whether to show NZ seasons, then click Compute Drought Index. If rainfall was not loaded, rainfall indices are disabled and SGI remains available.

### Groundwater forecasting (`src/plotting/forecasting/`)

Interactive forecasting and verification for groundwater levels, using the same loaded wide table as the other tools.

- **Models:** persistence, seasonal-naive, AR(1) ± rainfall, SARIMAX-style seasonal ARX, Random Forest (recursive), gradient boosting (recursive + direct multistep)
- **Point verification:** time-ordered hold-out with MAE, RMSE, bias, NSE, and KGE (unchanged)
- **Prediction intervals:** lead-time residual quantiles (~80% nominal) from rolling-origin folds, plus empirical coverage on the latest hold-out
- **Probabilistic verification** (`src/verification`, reusable): fair ensemble CRPS from residual ensembles (Gaussian fallback), Brier score for low-level/drought events (train 20th percentile), reliability diagrams with per-bin counts, lead-time RMSE/skill vs persistence and seasonal-naive — ensembles use earlier folds only (no future leakage)
- **Export:** verification CSV and figure JSON from the forecasting dashboard
- **Rolling-origin backtest:** repeat hold-outs at several origins (AR or RF) and report mean skill
- **Random Forest:** lag-1 rainfall features (issue-time valid) and feature-importance table
- **Compare all models** on the same hold-out, ranked by RMSE (also shows CRPS/Brier)
- NZ season overlays and a colour-coded forecasting guide for non-specialist users
- Works with or without rainfall (rainfall only enriches the AR model when `mm_Rain` is present)

```python
from src.plotting.forecasting import run_forecasting

run_forecasting(data, well_columns)  # Dash app on port 8059
```

**Interactive controls:** Select well, model (Compare all models, or Rolling-origin backtest), forecast horizon, rainfall use (when available), and season overlays, then click Run Forecast. The plot shows recent observations, hold-out observed vs predicted, a forward forecast with residual interval, and (for rolling-origin) a fold-metrics table.

### Environmental data processing (`src/environmental_data/`)

Bring weather / ocean / climate grids into Ground-Insight without inventing a second data model.

- **Open** NetCDF with xarray + netCDF4 (GRIB via cfgrib when installed)
- **Inspect** variables, dims, units and detected time/lat/lon/level coordinates
- **Extract** point series (nearest / linear / IDW), bounding-box spatial mean, or multi-point wide tables
- **Coordinates:** automatic longitude convention alignment (0–360 ↔ ±180); optional NZTM↔WGS84 via `pyproj`
- **Resample** (e.g. daily mean/sum) and apply **registered** unit conversions only
- **Output** `DateTime` + named column — same wide layout as groundwater CSVs
- **Session handoff:** publish an extract into the in-memory workspace as `mm_Rain` (or keep the column name); Forecasting, Drought Indices, Anomaly Detection and Statistical Analysis then reuse that table without re-exporting CSV
- Library helpers: `open_environmental_dataset`, `extract_point_timeseries`, `extract_bbox_timeseries`, `extract_multipoint_timeseries`, `merge_extracted_with_wells`; session helpers in `src.session`

```python
from src.environmental_data import (
    open_environmental_dataset,
    extract_point_timeseries,
    run_environmental_data,
)

ds = open_environmental_dataset(r"C:\data\era5.nc")
frame = extract_point_timeseries(ds, variable="tp", lat=-45.0, lon=170.0, method="nearest")
run_environmental_data()  # Dash app on port 8060
```

GRIB is optional: `pip install cfgrib` plus a working **eccodes** system library. If GRIB open fails, convert to NetCDF externally or use NetCDF products.

### Groundwater clustering (`src/plotting/clustering/` · menu **13**)

Open this from `Gwldd.ipynb` the same way as the other tools: run the notebook cells, then choose **13. Groundwater Clustering**. The board uses the groundwater table already loaded from the local CSV named in the paths cell, and it starts on that person's computer. Those CSV files stay in the project folder and are not added to GitHub.

Interactive clustering of the loaded wide table. Choose what each item is (sites, years at one site, site–years, months, NZ season–years, or daily records), then a method (K-Means, Mini-batch K-Means, hierarchical Ward, Gaussian mixture, DBSCAN, OPTICS, spectral, BIRCH, or mean shift). Each method, feature scaling, silhouette, and the PCA map call scikit-learn. Filters cover date range, a specific year, NZ season, resample, and optional 7-day rolling mean. Daily mode can add `mm_Rain` when present. DBSCAN eps can be left blank so the neighbourhood is chosen from the data.

Results open with the groundwater level plot, then a PCA cluster map, cluster level by year, a year–month level heatmap, cluster year–month heatmaps, silhouette (and Auto-k search), insight rows, membership, Years and Cluster years tables, and styled Excel / CSV export.

```python
from src.plotting.clustering import run_clustering_dashboard

run_clustering_dashboard(data, well_columns)
```

## Visualisation menu

When you run `main_unified()`, you can select:

1. Static interactive plot  
2. Julian plot  
3. Subplots  
4. Overlay  
5. Monthly statistics  
6. Statistical Analysis (comparison + multivariate + rainfall–GW response)
7. Anomaly Detection (outliers + sampling freq + Pettitt/CUSUM + bootstrap)
8. Extreme value analysis (Block Maxima)
9. Extreme value analysis (POT)
10. Wavelet analysis
11. Interactive Mann-Kendall
12. Batch Mann-Kendall
13. Groundwater Clustering
14. Drought Indices (SPI / SGI / RAI)
15. Groundwater Forecasting
16. Environmental Data Processing (NetCDF / GRIB)
17. Exit

One tool runs per `main_unified()` call. To open another tool, run the notebook cell / entry point again.

## Data on GitHub

CSV and data folders are excluded from the repository. Clone the repo, then add your own data locally before running the notebook. Folder layouts, column names, and examples for `large_dataset` and `folder_mode_data` are documented in **[`DATA.md`](DATA.md)**.

## Publishing to GitHub

From this folder:

```bash
git init
git add .
git commit -m "Initial commit: Ground Insight groundwater analysis toolkit"
```

Repository: **https://github.com/Paul-Oluwunmi/Ground-Insight**

```bash
git branch -M main
git remote add origin https://github.com/Paul-Oluwunmi/Ground-Insight.git
git push -u origin main
```

## How to cite

If you use Ground Insight in a report, thesis, or publication, please cite the repository (prefer a [release version](https://github.com/Paul-Oluwunmi/Ground-Insight/releases) when available):

> Oluwunmi, P. (2026). Ground Insight (Version 0.1.0) [Computer software]. https://github.com/Paul-Oluwunmi/Ground-Insight

Citation metadata is also in [`CITATION.cff`](CITATION.cff) (GitHub’s “Cite this repository”).

## Contact

Questions and feedback: open a [GitHub Issue](https://github.com/Paul-Oluwunmi/Ground-Insight/issues).

## Acknowledgements

Built with Dash, Plotly, PyWavelets, emcee, pandas, polars, PyArrow, SciPy, statsmodels, scikit-learn, pymannkendall, and spei.
