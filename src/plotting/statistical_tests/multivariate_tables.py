"""
HTML tables for multivariate analysis results.
"""

from __future__ import annotations

from dash import html

from src.utils.dashboard_styles import COLORS, FONT_FAMILY


def _fmt(value, digits=4):
    try:
        v = float(value)
        if v != v:
            return "n/a"
        return f"{v:.{digits}f}"
    except Exception:
        return "n/a"


def _td(**extra):
    style = {
        "padding": "8px 10px",
        "border": f"1px solid {COLORS['border']}",
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
    }
    style.update(extra)
    return style


def _th():
    return {
        "padding": "8px 10px",
        "border": f"1px solid {COLORS['border']}",
        "backgroundColor": COLORS["light"],
        "fontFamily": FONT_FAMILY,
        "color": COLORS["text"],
        "textAlign": "left",
    }


def alignment_summary(aligned: dict) -> html.Div:
    if not aligned.get("ok"):
        return html.Div(
            aligned.get("message", "Alignment failed."),
            style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
        )
    return html.P(
        (
            f"Aligned {aligned['n']} complete daily rows × {aligned['p']} columns "
            f"(dropped {aligned.get('dropped_incomplete', 0)} incomplete). "
            f"Columns: {', '.join(aligned['columns'])}."
        ),
        style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
    )


def regression_table(fit: dict) -> html.Div:
    if not fit.get("ok"):
        return html.Div(
            fit.get("message", "Regression unavailable."),
            style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
        )
    header = ["Term", "Coefficient", "Std error", "t", "p"]
    body = []
    for i, name in enumerate(fit["coef_names"]):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(name, style=_td(fontWeight="bold")),
                    html.Td(_fmt(fit["coefficients"][i]), style=_td()),
                    html.Td(_fmt(fit["std_errors"][i]), style=_td()),
                    html.Td(_fmt(fit["t_stats"][i]), style=_td()),
                    html.Td(_fmt(fit["p_values"][i]), style=_td()),
                ],
                style={"backgroundColor": tone},
            )
        )
    return html.Div(
        [
            html.H4(
                f"Multiple regression → {fit['target']}",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"n={fit['n']}, predictors={fit['k']}, "
                    f"R²={_fmt(fit['r2'])}, adj-R²={_fmt(fit['adj_r2'])}, "
                    f"RMSE={_fmt(fit['rmse'])}."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style={"marginTop": "12px", "fontFamily": FONT_FAMILY},
    )


def feature_rank_table(ranks_result: dict) -> html.Div:
    if not ranks_result.get("ok"):
        return html.Div(
            ranks_result.get("message", "Feature ranking unavailable."),
            style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
        )
    ranks = ranks_result.get("ranks") or []
    header = ["Rank", "Feature", "|r|", "r", "p", "n"]
    body = []
    for i, row in enumerate(ranks, start=1):
        tone = COLORS["background"] if i % 2 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(str(i), style=_td()),
                    html.Td(row["feature"], style=_td(fontWeight="bold")),
                    html.Td(_fmt(row["abs_correlation"]), style=_td()),
                    html.Td(_fmt(row["correlation"]), style=_td()),
                    html.Td(_fmt(row["p_value"]), style=_td()),
                    html.Td(str(row["n"]), style=_td()),
                ],
                style={"backgroundColor": tone},
            )
        )
    return html.Div(
        [
            html.H4(
                f"Feature ranking vs {ranks_result.get('target')}",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                "Ranked by absolute correlation with the target (complete pairwise cases).",
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style={"marginTop": "12px", "fontFamily": FONT_FAMILY},
    )


def stepwise_table(step_result: dict) -> html.Div:
    if not step_result.get("ok"):
        return html.Div(
            step_result.get("message", "Stepwise selection unavailable."),
            style={"color": COLORS["danger"], "fontFamily": FONT_FAMILY},
        )
    hist = step_result.get("history") or []
    if not hist:
        return html.Div(
            "No features selected (insufficient gain or data).",
            style={"color": COLORS["text_hint"], "fontFamily": FONT_FAMILY},
        )
    header = ["Step", "Added", "Features", "R²", "adj-R²", "RMSE", "Δ adj-R²"]
    body = []
    for i, row in enumerate(hist):
        tone = COLORS["background"] if i % 2 == 0 else COLORS["light"]
        body.append(
            html.Tr(
                [
                    html.Td(str(row["step"]), style=_td()),
                    html.Td(row["added"], style=_td(fontWeight="bold")),
                    html.Td(", ".join(row["features"]), style=_td()),
                    html.Td(_fmt(row["r2"]), style=_td()),
                    html.Td(_fmt(row["adj_r2"]), style=_td()),
                    html.Td(_fmt(row["rmse"]), style=_td()),
                    html.Td(_fmt(row["gain_adj_r2"]), style=_td()),
                ],
                style={"backgroundColor": tone},
            )
        )
    return html.Div(
        [
            html.H4(
                f"Forward selection → {step_result.get('target')}",
                style={"color": COLORS["text"], "fontFamily": FONT_FAMILY},
            ),
            html.P(
                (
                    f"Selected: {', '.join(step_result.get('selected') or [])}. "
                    f"Final adj-R²={_fmt(step_result.get('final_adj_r2'))}."
                ),
                style={"color": COLORS["text_muted"], "fontFamily": FONT_FAMILY},
            ),
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(h, style=_th()) for h in header])),
                    html.Tbody(body),
                ],
                style={"width": "100%", "borderCollapse": "collapse"},
            ),
        ],
        style={"marginTop": "12px", "fontFamily": FONT_FAMILY},
    )
