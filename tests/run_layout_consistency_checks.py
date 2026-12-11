"""
Layout / theme consistency checks for Ground-Insight Dash tools
(not named test_*.py — gitignore).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.dashboard_styles import COLORS, FONT_FAMILY, styles as SUITE


def _walk(node):
    if node is None:
        return
    yield node
    children = getattr(node, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            yield from _walk(child)
    else:
        yield from _walk(children)


def _type_name(node) -> str:
    return type(node).__name__


def _style(node) -> dict:
    return dict(getattr(node, "style", None) or {})


def _find_first(layout, type_name: str):
    for node in _walk(layout):
        if _type_name(node) == type_name:
            return node
    return None


def check_h1(layout, tool: str) -> list[str]:
    issues = []
    h1 = _find_first(layout, "H1")
    if h1 is None:
        return [f"{tool}: missing H1"]
    st = _style(h1)
    expected = SUITE["title"]
    for key in ("fontFamily", "color", "textAlign", "fontWeight"):
        got = st.get(key)
        want = expected.get(key)
        if got != want:
            issues.append(f"{tool}: H1.{key}={got!r} expected {want!r}")
    return issues


def check_root_font(layout, tool: str) -> list[str]:
    issues = []
    st = _style(layout)
    font = st.get("fontFamily")
    if font and font != FONT_FAMILY:
        issues.append(f"{tool}: root fontFamily={font!r} expected {FONT_FAMILY!r}")
    color = st.get("color")
    if color and str(color).lower() not in {COLORS["text"].lower(), "#2c3e50"}:
        issues.append(f"{tool}: root color={color!r} expected {COLORS['text']!r}")
    return issues


def build_layouts():
    wells = ["WellA", "WellB"]
    layouts = {}

    from src.plotting.statistical_tests.layout import create_layout as stats_layout

    layouts["Statistical Analysis"] = stats_layout(wells, has_rainfall=True)

    from src.plotting.anomaly_detection.layout import create_layout as anom_layout

    layouts["Anomaly Detection"] = anom_layout(wells, has_rainfall=True)

    from src.plotting.drought_indices.layout import create_layout as drought_layout

    layouts["Drought Indices"] = drought_layout(wells, has_rainfall=True)

    from src.plotting.forecasting.layout import create_layout as fc_layout

    layouts["Groundwater Forecasting"] = fc_layout(wells, has_rainfall=True)

    from src.environmental_data.dashboard.layout import create_layout as env_layout

    layouts["Environmental Data"] = env_layout("")

    from src.plotting.overlay.layout import create_layout as overlay_layout

    layouts["Overlay"] = overlay_layout(wells)

    from src.plotting.subplot.layout import create_layout as subplot_layout

    layouts["Subplots"] = subplot_layout(wells)

    from src.plotting.extreme_value_analysis_pot.dashboard.layout import (
        create_layout as pot_layout,
    )

    layouts["EVA POT"] = pot_layout(wells)
    return layouts


def check_shared_tokens():
    issues = []
    if SUITE["title"]["fontFamily"] != FONT_FAMILY:
        issues.append("suite title font mismatch")
    if SUITE["title"]["color"] != COLORS["text"]:
        issues.append("suite title colour mismatch")
    if SUITE["button"]["backgroundColor"] != COLORS["primary"]:
        issues.append("suite button colour mismatch")
    # Local style modules must re-export the same dict
    from src.plotting.anomaly_detection.styles import styles as a
    from src.plotting.drought_indices.styles import styles as d
    from src.plotting.forecasting.styles import styles as f
    from src.plotting.statistical_tests.styles import styles as s
    from src.environmental_data.dashboard.styles import styles as e

    for name, local in [
        ("anomaly", a),
        ("drought", d),
        ("forecasting", f),
        ("statistical_tests", s),
        ("env", e),
    ]:
        if local is not SUITE and local != SUITE:
            # identity preferred; equality of title token is the contract
            if local.get("title") != SUITE["title"]:
                issues.append(f"{name} styles.title diverges from shared suite")
            if local.get("button") != SUITE["button"]:
                issues.append(f"{name} styles.button diverges from shared suite")
    return issues


def main():
    issues = check_shared_tokens()
    layouts = build_layouts()
    for name, layout in layouts.items():
        issues.extend(check_h1(layout, name))
        issues.extend(check_root_font(layout, name))

    print(f"Checked {len(layouts)} Dash layouts against shared suite tokens.")
    if issues:
        print("ISSUES:")
        for item in issues:
            print(" -", item)
        raise SystemExit(1)
    print("All checked Dash tools share H1 / font / colour tokens.")
    print("Tools:", ", ".join(layouts))
    print("Note: Julian plot and Monthly statistics are Plotly figures, not Dash apps.")
    print("Mann–Kendall is a batch/report runner, not a Dash layout.")


if __name__ == "__main__":
    main()
