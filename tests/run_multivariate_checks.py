"""
Known-example checks for src.multivariate (not named test_*.py — gitignore).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.multivariate import (
    build_feature_matrix,
    correlation_matrix,
    ols_regression,
    partial_correlation_matrix,
    rank_by_correlation,
    run_pca,
    stepwise_r2_forward,
)


def test_perfect_pearson():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 2 * x + 3
    mat = np.column_stack([x, y])
    res = correlation_matrix(mat, ["x", "y"], method="pearson")
    assert abs(res["correlation"][0, 1] - 1.0) < 1e-9


def test_ols_known_coefficients():
    rng = np.random.default_rng(1)
    x1 = rng.normal(size=300)
    x2 = rng.normal(size=300)
    y = 1.5 + 2.0 * x1 - 0.5 * x2 + rng.normal(0, 0.01, size=300)
    mat = np.column_stack([y, x1, x2])
    fit = ols_regression(mat, ["y", "x1", "x2"], "y")
    assert fit["ok"]
    # intercept, x1, x2
    assert abs(fit["coefficients"][0] - 1.5) < 0.05
    assert abs(fit["coefficients"][1] - 2.0) < 0.05
    assert abs(fit["coefficients"][2] + 0.5) < 0.05
    assert fit["r2"] > 0.99


def test_pca_variance_sums_to_one():
    rng = np.random.default_rng(2)
    mat = rng.normal(size=(100, 4))
    pca = run_pca(mat, ["a", "b", "c", "d"])
    assert pca["ok"]
    total = float(np.sum(pca["explained_variance_ratio"]))
    # explained_variance_ratio is only for returned components (= all)
    assert abs(total - 1.0) < 1e-8
    assert abs(float(pca["cumulative_variance_ratio"][-1]) - 1.0) < 1e-8


def test_feature_rank_orders_stronger_first():
    rng = np.random.default_rng(3)
    t = rng.normal(size=250)
    strong = t + rng.normal(0, 0.05, size=250)
    weak = rng.normal(size=250)
    mat = np.column_stack([t, strong, weak])
    ranks = rank_by_correlation(mat, ["t", "strong", "weak"], "t")
    assert ranks["ok"]
    assert ranks["ranks"][0]["feature"] == "strong"


def test_alignment_and_partial_safe():
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    df = pd.DataFrame(
        {
            "DateTime": dates,
            "W1": np.linspace(1, 2, 120),
            "W2": np.linspace(2, 3, 120),
            "mm_Rain": np.random.default_rng(0).exponential(1, 120),
        }
    )
    aligned = build_feature_matrix(df, ["W1", "W2", "mm_Rain"])
    assert aligned["ok"] and aligned["n"] >= 30
    part = partial_correlation_matrix(aligned["matrix"], aligned["columns"])
    assert "correlation" in part
    steps = stepwise_r2_forward(aligned["matrix"], aligned["columns"], "W1")
    assert steps["ok"]


def test_existing_ttest_still_imports():
    from src.plotting.statistical_tests.statistics import calculate_statistics

    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([2.0, 3.0, 4.0, 5.0])
    out = calculate_statistics(a, b)
    assert "p_value" in out and "effect_size" in out


if __name__ == "__main__":
    test_perfect_pearson()
    test_ols_known_coefficients()
    test_pca_variance_sums_to_one()
    test_feature_rank_orders_stronger_first()
    test_alignment_and_partial_safe()
    test_existing_ttest_still_imports()
    print("ALL MULTIVARIATE CHECKS PASSED")
