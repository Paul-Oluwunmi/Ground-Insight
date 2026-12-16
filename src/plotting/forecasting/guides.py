"""
Interpretation guide for Groundwater Forecasting.

Written for people who are not forecasting specialists: every abbreviation is
spelled out and explained in plain UK English. Names in the "models" section
match the names in the model dropdown.
"""

from dash import html

from src.utils.dashboard_styles import COLORS, guide_header_cells

from .constants import MIN_AR_POINTS, MIN_SARIMAX_POINTS
from .settings import DEFAULT_SETTINGS as D
from .styles import styles


def _pct(fraction):
    return f"{fraction * 100:g}%"


def _cell(children, bg=None):
    style = dict(styles["table_cell"])
    if bg:
        style["backgroundColor"] = bg
    return html.Td(children, style=style)


def _lines(items):
    """Several short lines inside one cell."""
    return [html.Div(text, style={"marginBottom": "4px"}) for text in items]


def _dot(color, label):
    return [html.Span("● ", style={"color": color, "fontSize": "16px"}), label]


def _name(short, full=None):
    """Bold name, with what it stands for underneath."""
    parts = [html.Div(short, style={"fontWeight": "bold"})]
    if full:
        parts.append(
            html.Div(full, style={"fontSize": "12px", "color": COLORS["text_muted"]})
        )
    return parts


def _guide_sections():
    """List of (section title, rows). Each row is (measure, description, interpretation)."""
    c = COLORS
    lower = html.Span("Lower is better. ", style={"fontWeight": "bold"})

    reading_the_plot = [
        (
            _name("Horizon"),
            "How many days ahead you want to forecast.",
            "Short horizons (a few days) are far more reliable than long ones (months).",
        ),
        (
            _name("Data range"),
            "The first and last day of data the tool may use. It starts as your whole "
            "record; pick any start and end you like.",
            "Everything uses only this range, and the forecast starts the day after the end "
            "date. A longer range gives the models more to learn from.",
        ),
        (
            _name("Training"),
            "The earlier part of the record used to fit the model (black line).",
            "The model may only learn from these days for the validation test.",
        ),
        (
            _name("Validation"),
            "The most recent days held back to test the model (red line). Also called "
            "a hold-out or test set.",
            "A fair check, because the model never sees these days while fitting.",
        ),
        (
            _dot(c["warning"], "Model (on validation)"),
            "What the model predicted for the validation days.",
            "The closer it sits to the red Validation line, the better.",
        ),
        (
            _dot(c["primary"], "Forecast"),
            "The prediction for days after your last measurement (blue line).",
            "Starts at the Forecast origin marker. There are no observations here yet.",
        ),
        (
            _name("Compare all models"),
            "One plot with Training, Validation, and every model's forecast overlaid. "
            "Click a name in the legend to hide or show that series.",
            "Same idea as published multi-model comparison plots. Use the table below "
            "for scores; use the legend to compare lines by eye.",
        ),
        (
            _name("Prediction band"),
            f"The shaded area: a range that should hold about {_pct(D.interval_coverage)} "
            "of real values (the default; you can change it under Advanced settings). "
            "It is worked out from how wrong the model was in earlier tests.",
            "That share of real values should land inside it. The coverage table "
            "checks whether that really happened.",
        ),
        (
            _name("Coverage"),
            "How often the real values fell inside the prediction band during the test.",
            "Close to the band's percentage is good. Much lower means the band is "
            "too narrow, so treat the forecast with more caution.",
        ),
        (
            _dot(c["danger"], "Possible level shift"),
            "A change in the average level of your data, for example because a "
            "sensor was moved or replaced. The tool runs the Pettitt test (a "
            "standard change-point test) on the monthly average levels of the "
            "selected well each time you run a forecast. It only warns you and "
            "never changes your data.",
            "A flagged change may be real (the water really did shift) or a problem "
            "with the data. Check your field notes. If it is a problem, trim the "
            "data from before it. Until then, trust the forecast less.",
        ),
        (
            _name("Rolling-origin test", "also called a backtest"),
            "The validation test repeated from several earlier starting points, "
            "walking back through your record.",
            "An average over several tests is more trustworthy than a single test.",
        ),
    ]

    models = [
        (
            _name("Persistence"),
            "The simplest guess: tomorrow equals the last measured level (no change).",
            "This is the yardstick. A model is only worth using if it beats persistence.",
        ),
        (
            _name("Seasonal-naive"),
            f"Each day is forecast to be the same as it was {D.seasonal_naive_days} days "
            "earlier (the same day a year earlier by default).",
            "Works when the yearly pattern repeats closely. Otherwise it is usually poor.",
        ),
        (
            _name("AR(1)", "autoregressive, order 1; statsmodels"),
            "Tomorrow's level is worked out from today's level, plus rainfall if you "
            "choose to use it. Over a long forecast it drifts back towards the "
            "usual level of the well. Fitted by the statsmodels package.",
            "A safe, simple choice. statsmodels keeps the fitted model stable, so "
            "forecasts cannot run away.",
        ),
        (
            _name("SARIMAX", "seasonal ARIMA with an extra input (rainfall); statsmodels"),
            "Forecasts each day's change in level from the change the day before, "
            "the change a week earlier (the repeat length is a setting), and rainfall. "
            "Fitted by the statsmodels package.",
            "Good for the next few days. Its memory fades quickly, so longer "
            "forecasts flatten out. Always compare it with persistence.",
        ),
        (
            _name("Random Forest", "recursive"),
            "A machine-learning model made of many small decision trees. It looks at "
            "recent changes in level, the time of year and rainfall, predicts "
            "tomorrow's change, then repeats that step for each day ahead.",
            "Copes with awkward, uneven patterns. Because it predicts changes, it can "
            "forecast levels higher or lower than any in your history. It needs "
            "scikit-learn, which does the fitting.",
        ),
        (
            _name("Compare all models"),
            "Runs every model on the same validation days, overlays them on one plot, "
            "and ranks them by RMSE in the table.",
            "Look at this first to see which model suits your well, then forecast with it.",
        ),
        (
            _name("Rolling-origin backtest", "AR(1) or Random Forest"),
            "Repeats the validation test at several earlier starting points for one "
            "chosen model.",
            "Use it to see how steady a model is over time, not just on one test.",
        ),
    ]

    scores = [
        (
            _name("MAE", "Mean Absolute Error"),
            "On average, how far the forecast was from the real value, in the same "
            "units as your data (for example metres).",
            [lower, "An MAE of 0.10 means the forecast was typically 10 cm out if your data are in metres."],
        ),
        (
            _name("RMSE", "Root Mean Square Error"),
            "Similar to MAE, but big misses count for much more than small ones.",
            [lower, "If RMSE is a lot bigger than MAE, a few forecasts were badly wrong."],
        ),
        (
            _name("Bias"),
            "Whether the forecast tends to be too high or too low. It is the average "
            "of (forecast minus real value).",
            "Close to zero is best. Positive means usually too high; negative means usually too low.",
        ),
        (
            _name("NSE", "Nash–Sutcliffe Efficiency"),
            "Compares the model with a very lazy guess: always predicting the "
            "average level of the data the model was trained on.",
            _lines(
                [
                    "1 = perfect",
                    "0 = no better than guessing the average",
                    "below 0 = worse than guessing the average",
                ]
            ),
        ),
        (
            _name("KGE", "Kling–Gupta Efficiency"),
            "Another overall score. It checks three things together: whether the "
            "forecast rises and falls at the right times, whether it has the right "
            "spread, and whether it is too high or low.",
            "1 is perfect. Use it alongside NSE. Take care if your levels are close to "
            "zero or negative (for example measured relative to a datum), because KGE "
            "divides by the average level and can then be misleading.",
        ),
        (
            _name("PI", "Persistence Index"),
            "Compares the model with Persistence (last measured level held forward). "
            "It is the usual fairness check for groundwater forecasts. A positive PI "
            "only means the model beats the 'no change' guess. It does not mean the "
            "forecast is accurate, so also check the error size (RMSE) and the plot.",
            _lines(
                [
                    "1 = perfect",
                    "above 0 = beats Persistence",
                    "0 = no better than Persistence",
                    "below 0 = worse than Persistence",
                ]
            ),
        ),
        (
            _name("CRPS", "Continuous Ranked Probability Score"),
            "Scores the whole range of the forecast, not just the single best guess. "
            "A forecast that is both accurate and honest about its uncertainty scores well.",
            [lower, "It uses only earlier tests, so no future information leaks in."],
        ),
        (
            _name("Brier score"),
            "Scores the chance the model gives of a low-water event, meaning the "
            f"level being among the lowest {_pct(D.event_quantile)} of the readings in "
            "your data by default. This is the threshold-level method used in "
            "groundwater-drought studies, which use percentiles such as the lowest "
            "10% or 20%. Those studies often set the threshold separately for each "
            "month; here it is one value for the whole record. Your readings must "
            "be water levels, not depth to water.",
            "0 is perfect and 1 is worst. Compare models on the same event. You can "
            "change the percentage.",
        ),
        (
            _name("Reliability diagram"),
            "Compares the chances the model gave with how often the event really happened.",
            "Points close to the diagonal line mean the chances can be trusted.",
        ),
        (
            _name("Lead time"),
            "How many days ahead a particular forecast day is. Day 1 is the next day.",
            "Forecasts are normally best at short lead times and get worse further out.",
        ),
        (
            _name("Lead-time skill"),
            "How much better the model is than Persistence and Seasonal-naive on "
            "each forecast day. It is 1 minus the model's RMSE divided by the "
            "baseline's RMSE.",
            "Above 0 means the model beats that baseline on that day. Below 0 means it does not.",
        ),
    ]

    your_data = [
        (
            _name("Gaps and missing data"),
            "Your record does not need to be continuous. Days are counted on the "
            "calendar, so a gap never shifts anything. Models learn only from days "
            f"that were really measured. Gaps of up to {D.max_gap_days} days are bridged by "
            "default, for the machine-learning inputs only.",
            "A long gap just means less to learn from. If the most recent days "
            "(beyond the gap limit) are missing, the machine-learning models stop "
            "with a clear message.",
        ),
        (
            _name("Rainfall"),
            "Missing rainfall is never treated as zero; those days are skipped. "
            "Future rain is unknown, so the model is run once for each earlier year, "
            "using the rainfall measured on the same calendar dates that year, and "
            "the forecasts are averaged. Only years with complete rainfall for those "
            "dates are used; with none, rainfall is left out and a note says so.",
            "It is not a rain forecast. Clear the rainfall column (None) to run without rain.",
        ),
        (
            _name("Advanced settings"),
            "The few settings that control how a forecast is tested and scored: the "
            "width of the prediction band, the number and spacing of earlier tests, "
            "the low-water event, the level-shift check and the SARIMAX repeat length. "
            "Nothing is tied to one well or one site.",
            "The models themselves use the default settings of their packages "
            "(statsmodels and scikit-learn). Change one thing at a time and compare "
            "the scores. The rainfall column is chosen next to the well.",
        ),
        (
            _name("Assumptions and limitations"),
            _lines(
                [
                    "Forecasts carry on recent behaviour. There is no long-term trend, "
                    "pumping or climate-change term.",
                    "The band assumes future errors will look like past errors on the "
                    "same forecast day. Because the earlier tests overlap, the band "
                    "can be a little too narrow.",
                    f"Each model needs a minimum number of daily values (between "
                    f"{MIN_AR_POINTS} and {MIN_SARIMAX_POINTS}). The tool says so if "
                    "there are too few.",
                ]
            ),
            _lines(
                [
                    "A sudden jump in the data (see 'Possible level shift') upsets the "
                    "models and the band.",
                    "Check the coverage and lead-time skill tables before relying on "
                    "a forward forecast.",
                ]
            ),
        ),
    ]

    sources = [
        (
            _name("Persistence and Seasonal-naive"),
            "Standard benchmark forecasts.",
            "Hyndman and Athanasopoulos, Forecasting: Principles and Practice.",
        ),
        (
            _name("AR(1), SARIMAX, Random Forest"),
            "The packages that fit AR(1), SARIMAX and Random Forest.",
            "statsmodels SARIMAX (Seabold and Perktold 2010); regression with ARIMA "
            "errors as in Forecasting: Principles and Practice; scikit-learn "
            "RandomForestRegressor (Breiman 2001).",
        ),
        (
            _name("Rolling-origin test; changes instead of levels"),
            "Testing from several earlier starting points; machine-learning models "
            "that predict changes so they can leave the range seen in training.",
            "The skforecast package (backtesting and differencing documentation).",
        ),
        (
            _name("Prediction band"),
            "Percentiles of past forecast errors at each lead time.",
            "In the spirit of the bootstrapped-residual intervals in Forecasting: "
            "Principles and Practice and the interval options in skforecast.",
        ),
        (
            _name("PI, NSE, KGE"),
            "Persistence Index, Nash–Sutcliffe and Kling–Gupta efficiencies.",
            "Kitanidis and Bras 1980; Nash and Sutcliffe 1970; Gupta et al. 2009. "
            "PI and NSE are defined as in Wunsch et al. 2021 (Hydrology and Earth "
            "System Sciences), a groundwater-forecasting study.",
        ),
        (
            _name("CRPS, Brier score, reliability diagram"),
            "Standard probabilistic forecast verification.",
            "Brier 1950; Hersbach 2000 (CRPS); the fair CRPS of Ferro 2014.",
        ),
        (
            _name("Low-water event"),
            "A reading below a percentile of the record.",
            "The threshold-level method, for example the 80th-percentile exceedance "
            "level in Hydrology and Earth System Sciences 24, 4853 (2020).",
        ),
        (
            _name("Level shift"),
            "Pettitt change-point test on monthly means.",
            "Pettitt 1979; used on groundwater levels in published studies.",
        ),
        (
            _name("Unknown future rain"),
            "One run per past year's rainfall on the same dates, then averaged.",
            "Ensemble streamflow prediction, US National Weather Service.",
        ),
    ]

    return [
        ("Reading the plot", reading_the_plot),
        ("The models", models),
        ("The scores, explained", scores),
        ("Your data and the limits", your_data),
        ("Where the methods come from", sources),
    ]


def _section_row(title):
    style = dict(styles["table_cell"])
    style.update(
        {
            "backgroundColor": COLORS["border"],
            "fontWeight": "bold",
            "fontSize": "15px",
        }
    )
    return html.Tr(html.Td(title, colSpan=3, style=style))


def create_forecast_guide(has_rainfall: bool):
    """Guide table: Measure | Description | Interpretation."""
    if has_rainfall:
        rain_note = html.Span(
            [
                html.Span("● ", style={"color": COLORS["success"], "fontSize": "18px"}),
                "Rainfall loaded: AR(1), SARIMAX and the machine-learning models can use it.",
            ]
        )
    else:
        rain_note = html.Span(
            [
                html.Span("● ", style={"color": COLORS["warning"], "fontSize": "18px"}),
                "No rainfall loaded: all models still run using groundwater history only.",
            ]
        )

    header_styles, header_labels = guide_header_cells(
        "Measure", "What it means", "How to read it"
    )

    body = []
    for title, rows in _guide_sections():
        body.append(_section_row(title))
        for i, (measure, description, interpretation) in enumerate(rows):
            bg = COLORS["light"] if i % 2 else None
            body.append(
                html.Tr(
                    [
                        _cell(measure, bg=bg),
                        _cell(description, bg=bg),
                        _cell(interpretation, bg=bg),
                    ]
                )
            )

    return html.Div(
        [
            html.H3("Groundwater Forecasting Guide", style=styles["section_heading"]),
            html.P(
                "You do not need to be a statistician to use this tool. Pick a well, "
                "choose a model (or Compare all models), set how many days ahead you "
                "want, and press Run Forecast.",
                style={"marginBottom": "10px", "color": COLORS["text_muted"]},
            ),
            html.P(rain_note, style={"marginBottom": "15px", "color": COLORS["text_muted"]}),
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
                    html.Tbody(body),
                ],
                style={
                    "width": "100%",
                    "borderCollapse": "collapse",
                    "border": f"1px solid {COLORS['border']}",
                    "marginTop": "10px",
                },
            ),
            html.P(
                "Tip: a model is only useful if it beats Persistence. Check the "
                "average over several tests before trusting a forward forecast.",
                style={
                    "color": COLORS["text_hint"],
                    "fontSize": "13px",
                    "marginTop": "12px",
                },
            ),
        ],
        style=styles["guide_container"],
    )
