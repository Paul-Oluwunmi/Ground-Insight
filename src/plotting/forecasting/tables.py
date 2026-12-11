"""
HTML summary tables for forecasting metrics and backtests.
"""

from __future__ import annotations

from dash import html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY


def _fmt(value, digits=4):
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "n/a"


def _td_style(**extra):
    style = {
        "padding": "10px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    }
    style.update(extra)
    return style


def _th_style():
    return {
        "padding": "10px",
        "border": f"1px solid {COLORS['border']}",
        "backgroundColor": COLORS["light"],
        "textAlign": "left",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    }


def create_coverage_table(coverage: dict, interval_meta: dict) -> html.Div:
    """Report nominal vs empirical interval coverage on the latest hold-out."""
    if not coverage:
        return html.Div()
    emp = coverage.get("coverage", float("nan"))
    nom = coverage.get("nominal", float("nan"))
    n = coverage.get("n", 0)
    method = (interval_meta or {}).get("method", "lead_time_residual_quantiles")
    n_folds = (interval_meta or {}).get("n_folds", "—")
    prior = (interval_meta or {}).get("coverage_n_prior_folds", "—")

    if emp == emp:  # not NaN
        if abs(emp - nom) <= 0.15:
            tone = COLORS["success"]
        elif abs(emp - nom) <= 0.25:
            tone = COLORS["warning"]
        else:
            tone = COLORS["danger"]
        emp_txt = f"{emp:.1%}"
    else:
        tone = COLORS["text_hint"]
        emp_txt = "n/a"

    return html.Div(
        [
            html.H4(
                "Prediction-interval coverage",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"Method: {method}. Offsets from {prior} earlier rolling-origin "
                    f"folds; checked on the latest hold-out (n={n}). "
                    f"Total residual folds available: {n_folds}."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(
                                        "Nominal coverage",
                                        style=_td_style(fontWeight="bold"),
                                    ),
                                    html.Td(
                                        f"{nom:.0%}" if nom == nom else "n/a",
                                        style=_td_style(),
                                    ),
                                ]
                            ),
                            html.Tr(
                                [
                                    html.Td(
                                        "Empirical coverage (latest hold-out)",
                                        style=_td_style(fontWeight="bold"),
                                    ),
                                    html.Td(
                                        emp_txt,
                                        style=_td_style(
                                            color=tone, fontWeight="bold"
                                        ),
                                    ),
                                ]
                            ),
                        ]
                    )
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
            html.P(
                "Coverage near the nominal rate supports the interval. "
                "Large gaps mean the band is miscalibrated for this well/horizon.",
                style={
                    "color": COLORS["text_hint"],
                    "fontSize": "13px",
                    "marginTop": "8px",
                    "fontFamily": FONT_FAMILY,
                },
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )


def create_importance_table(importance: dict) -> html.Div:
    """Render Random Forest feature importances (sorted descending)."""
    if not importance:
        return html.Div()
    ranked = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)
    body = []
    for i, (name, val) in enumerate(ranked):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(name, style=_td_style()),
                    html.Td(f"{val:.4f}", style=_td_style()),
                ],
                style={"backgroundColor": tone},
            )
        )
    return html.Div(
        [
            html.H4(
                "Random Forest feature importance",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                "Mean decrease in impurity on the training lag features. "
                "Rain features are lag-1 so they are known at issue time.",
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Feature", style=_th_style()),
                                html.Th("Importance", style=_th_style()),
                            ]
                        )
                    ),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )


def create_metrics_table(metrics: dict, model: str, horizon: int) -> html.Div:
    """Render MAE / RMSE / Bias / NSE / KGE table with colour cues."""
    nse_val = metrics.get("NSE", float("nan"))
    if nse_val >= 0.5:
        nse_color = COLORS["success"]
    elif nse_val >= 0:
        nse_color = COLORS["warning"]
    else:
        nse_color = COLORS["danger"]

    rows = [
        ("Model", model),
        ("Horizon (days)", horizon),
        ("Hold-out points", metrics.get("n")),
        ("MAE (lower better)", _fmt(metrics.get("MAE"))),
        ("RMSE (lower better)", _fmt(metrics.get("RMSE"))),
        ("Bias (pred − obs)", _fmt(metrics.get("Bias"))),
        ("NSE (1 = perfect)", _fmt(metrics.get("NSE"))),
        ("KGE (1 = perfect)", _fmt(metrics.get("KGE"))),
    ]

    cell_label = {
        "border": f"1px solid {COLORS['border']}",
        "padding": "10px",
        "fontWeight": "bold",
        "color": COLORS["text"],
        "width": "45%",
        "fontFamily": FONT_FAMILY,
    }
    cell_value = {
        "border": f"1px solid {COLORS['border']}",
        "padding": "10px",
        "color": COLORS["text"],
        "fontFamily": FONT_FAMILY,
    }

    return html.Div(
        [
            html.H4(
                "Hold-out skill",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                [
                    "NSE cue: ",
                    html.Span(
                        _fmt(nse_val),
                        style={"color": nse_color, "fontWeight": "bold"},
                    ),
                    "  (green ≥ 0.5, amber ≥ 0, red < 0)",
                ],
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(label, style=cell_label),
                                    html.Td(str(value), style=cell_value),
                                ]
                            )
                            for label, value in rows
                        ]
                    )
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "10px"},
            ),
        ],
        style={"fontFamily": FONT_FAMILY},
    )


def create_rolling_origin_table(backtest: dict) -> html.Div:
    """Render rolling-origin fold metrics and mean summary."""
    folds = backtest.get("folds") or []
    summary = backtest.get("summary") or {}
    if not folds:
        return html.Div(
            "No rolling-origin folds.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )

    header = ["Origin", "MAE", "RMSE", "Bias", "NSE", "KGE", "n"]
    body = []
    for i, fold in enumerate(folds):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(fold.get("origin", ""), style=_td_style()),
                    html.Td(_fmt(fold.get("MAE")), style=_td_style()),
                    html.Td(_fmt(fold.get("RMSE")), style=_td_style()),
                    html.Td(_fmt(fold.get("Bias")), style=_td_style()),
                    html.Td(_fmt(fold.get("NSE")), style=_td_style()),
                    html.Td(_fmt(fold.get("KGE")), style=_td_style()),
                    html.Td(str(fold.get("n", "")), style=_td_style()),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Div(
        [
            html.H4(
                "Rolling-origin backtest",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"Mean over {summary.get('n_folds', len(folds))} origins — "
                    f"MAE={_fmt(summary.get('MAE'))}, RMSE={_fmt(summary.get('RMSE'))}, "
                    f"NSE={_fmt(summary.get('NSE'))}, KGE={_fmt(summary.get('KGE'))}."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th_style()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "10px"},
            ),
        ],
        style={"fontFamily": FONT_FAMILY},
    )


def create_comparison_table(rows: list) -> html.Div:
    """Render multi-model comparison ranked by RMSE."""
    if not rows:
        return html.Div(
            "No comparison results.",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )

    ranked = sorted(rows, key=lambda r: (r["metrics"].get("RMSE", 1e9)))
    header = ["Rank", "Model", "MAE", "RMSE", "Bias", "NSE", "KGE", "CRPS", "Brier"]
    body = []
    for i, row in enumerate(ranked, start=1):
        m = row["metrics"]
        tone = "#eafaf1" if i == 1 else (COLORS["background"] if i % 2 else COLORS["light"])
        body.append(
            html.Tr(
                [
                    html.Td(str(i), style=_td_style()),
                    html.Td(
                        row["model"],
                        style=_td_style(fontWeight="bold" if i == 1 else "normal"),
                    ),
                    html.Td(_fmt(m.get("MAE")), style=_td_style()),
                    html.Td(_fmt(m.get("RMSE")), style=_td_style()),
                    html.Td(_fmt(m.get("Bias")), style=_td_style()),
                    html.Td(_fmt(m.get("NSE")), style=_td_style()),
                    html.Td(_fmt(m.get("KGE")), style=_td_style()),
                    html.Td(_fmt(m.get("CRPS")), style=_td_style()),
                    html.Td(_fmt(m.get("Brier")), style=_td_style()),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Div(
        [
            html.H4(
                "Model comparison (same hold-out)",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                "Ranked by RMSE. CRPS/Brier use residual ensembles from earlier "
                "rolling-origin folds (lower is better).",
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th_style()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "10px"},
            ),
        ],
        style={"fontFamily": FONT_FAMILY},
    )


def create_probabilistic_table(verification: dict) -> html.Div:
    """CRPS and Brier summary for the latest hold-out residual ensemble."""
    if not verification:
        return html.Div()

    q = verification.get("threshold_quantile", 0.2)
    rows = [
        ("Method", verification.get("method", "—")),
        ("Ensemble members", verification.get("n_members", "—")),
        ("CRPS (ensemble, lower better)", _fmt(verification.get("CRPS"))),
        ("CRPS (Gaussian fallback)", _fmt(verification.get("CRPS_gaussian"))),
        ("CRPS sample size", verification.get("n_crps", "—")),
        (
            f"Drought threshold (train q={q:.0%})",
            _fmt(verification.get("threshold"), digits=3),
        ),
        ("Brier score (lower better)", _fmt(verification.get("Brier"))),
        ("Brier sample size", verification.get("n_brier", "—")),
    ]

    return html.Div(
        [
            html.H4(
                "Probabilistic verification",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                "CRPS scores the full predictive ensemble (point forecast + earlier-fold "
                "residuals). Brier scores P(level < drought threshold) from that ensemble.",
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Td(label, style=_td_style(fontWeight="bold")),
                                    html.Td(str(value), style=_td_style()),
                                ]
                            )
                            for label, value in rows
                        ]
                    )
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )


def create_lead_skill_table(lead_skill: dict) -> html.Div:
    """Per-lead RMSE and skill vs persistence / seasonal-naive."""
    if not lead_skill or not len(lead_skill.get("lead", [])):
        return html.Div()

    leads = lead_skill["lead"]
    # Show every lead for short horizons; otherwise sample for readability
    horizon = int(lead_skill.get("horizon", len(leads)))
    if horizon <= 14:
        indices = list(range(horizon))
    else:
        step = max(1, horizon // 15)
        indices = list(range(0, horizon, step))
        if indices[-1] != horizon - 1:
            indices.append(horizon - 1)

    header = [
        "Lead (day)",
        "RMSE model",
        "RMSE persistence",
        "RMSE seasonal",
        "Skill vs persistence",
        "Skill vs seasonal",
    ]
    body = []
    for i, idx in enumerate(indices):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(str(int(leads[idx])), style=_td_style()),
                    html.Td(_fmt(lead_skill["rmse_model"][idx]), style=_td_style()),
                    html.Td(
                        _fmt(lead_skill["rmse_persistence"][idx]), style=_td_style()
                    ),
                    html.Td(
                        _fmt(lead_skill["rmse_seasonal_naive"][idx]), style=_td_style()
                    ),
                    html.Td(
                        _fmt(lead_skill["skill_vs_persistence"][idx]), style=_td_style()
                    ),
                    html.Td(
                        _fmt(lead_skill["skill_vs_seasonal_naive"][idx]),
                        style=_td_style(),
                    ),
                ],
                style={"backgroundColor": tone},
            )
        )

    n_folds = lead_skill.get("n_folds", "—")
    return html.Div(
        [
            html.H4(
                "Lead-time skill vs baselines",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"RMSE by forecast day across {n_folds} rolling-origin folds. "
                    "Skill = 1 − RMSE_model / RMSE_baseline (positive ⇒ beats baseline)."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th_style()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )


def create_reliability_counts_table(reliability: dict) -> html.Div:
    """Sample counts and frequencies per probability bin."""
    if not reliability or int(reliability.get("n", 0) or 0) == 0:
        return html.Div(
            html.P(
                "Reliability diagram: insufficient event samples.",
                style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
            ),
            style={"marginTop": "8px"},
        )

    header = ["Bin", "Bin centre", "Mean forecast p", "Observed frequency", "Count"]
    body = []
    centers = reliability.get("bin_centers", [])
    fmean = reliability.get("forecast_mean", [])
    ofreq = reliability.get("observed_freq", [])
    counts = reliability.get("counts", [])
    for i in range(len(centers)):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(str(i + 1), style=_td_style()),
                    html.Td(_fmt(centers[i], digits=2), style=_td_style()),
                    html.Td(_fmt(fmean[i], digits=3), style=_td_style()),
                    html.Td(_fmt(ofreq[i], digits=3), style=_td_style()),
                    html.Td(str(int(counts[i])), style=_td_style()),
                ],
                style={"backgroundColor": tone},
            )
        )

    return html.Div(
        [
            html.H4(
                "Reliability bins",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"Pooled across rolling folds (n={reliability.get('n')} event forecasts). "
                    "Perfect reliability lies on the diagonal (forecast p = observed frequency)."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th_style()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse", "marginTop": "8px"},
            ),
        ],
        style={"marginTop": "16px", "fontFamily": FONT_FAMILY},
    )
