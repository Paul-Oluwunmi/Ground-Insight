"""
Reusable multivariate statistics (UI-agnostic).

correlation       — Pearson / Spearman matrices, partial correlation
regression        — OLS multiple regression + diagnostics
pca               — PCA via SVD on standardised columns
feature_selection — correlation ranking and simple stepwise R² selection
align             — build a complete-case feature matrix from well/rain columns
"""

from .align import build_feature_matrix
from .correlation import correlation_matrix, partial_correlation_matrix
from .feature_selection import rank_by_correlation, stepwise_r2_forward
from .pca import run_pca
from .regression import ols_regression

__all__ = [
    "build_feature_matrix",
    "correlation_matrix",
    "partial_correlation_matrix",
    "ols_regression",
    "run_pca",
    "rank_by_correlation",
    "stepwise_r2_forward",
]
