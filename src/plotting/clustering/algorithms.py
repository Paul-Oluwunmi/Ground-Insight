"""Clustering algorithms for Groundwater Clustering.

Each method calls the matching scikit-learn estimator. A small guard keeps
those estimators usable on this Windows environment, where threadpoolctl
cannot read thread counts from the installed MKL runtime.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import (
    DBSCAN,
    OPTICS,
    AgglomerativeClustering,
    Birch,
    KMeans,
    MeanShift,
    MiniBatchKMeans,
    SpectralClustering,
    estimate_bandwidth,
)
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .constants import (
    AUTO_EPS,
    AUTO_K,
    DENSITY_METHODS,
    K_METHODS,
    RANDOM_STATE,
)


def _allow_sklearn_thread_query() -> None:
    """Keep scikit-learn running when MKL cannot report its thread count."""
    try:
        from threadpoolctl import MKLController
    except Exception:
        return
    if getattr(MKLController, "_ground_insight_safe", False):
        return

    original_get = MKLController.get_num_threads
    original_set = MKLController.set_num_threads

    def _get(self):
        try:
            value = original_get(self)
        except OSError:
            return 1
        return 1 if value is None else value

    def _set(self, num_threads):
        try:
            return original_set(self, num_threads)
        except OSError:
            return None

    MKLController.get_num_threads = _get
    MKLController.set_num_threads = _set
    MKLController._ground_insight_safe = True


_allow_sklearn_thread_query()


def _clean_matrix(features: pd.DataFrame) -> Tuple[np.ndarray, pd.Index]:
    work = features.replace([np.inf, -np.inf], np.nan)
    work = work.fillna(work.median(numeric_only=True)).fillna(0.0)
    scaler = StandardScaler()
    x = scaler.fit_transform(work.to_numpy(dtype=float))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, work.index


def _silhouette(x: np.ndarray, labels: np.ndarray) -> Optional[float]:
    labels = np.asarray(labels, dtype=int)
    mask = labels >= 0
    if int(mask.sum()) < 3:
        return None
    kept = labels[mask]
    if len(set(kept.tolist())) < 2:
        return None
    try:
        return float(silhouette_score(x[mask], kept))
    except ValueError:
        return None


def _clamp_k(k: int, n: int) -> int:
    return int(max(2, min(int(k), n - 1)))


def _min_samples(min_samples: int) -> int:
    return int(max(1, int(min_samples or 5)))


def suggest_eps(x: np.ndarray, min_samples: int) -> float:
    """Neighbourhood from the k-distance knee of scikit-learn neighbours."""
    n = len(x)
    k = int(max(1, min(int(min_samples), n - 1)))
    neighbours = NearestNeighbors(n_neighbors=k)
    neighbours.fit(x)
    distances, _ = neighbours.kneighbors(x)
    kth = distances[:, -1]
    kth = kth[np.isfinite(kth) & (kth > 0)]
    if kth.size == 0:
        return 0.5
    ordered = np.sort(kth)
    if ordered.size == 1:
        return float(max(ordered[0], 1e-3))
    gaps = np.diff(ordered)
    cut = int(np.argmax(gaps))
    typical = float(np.median(gaps))
    if typical > 0 and float(gaps[cut]) >= 1.5 * typical:
        eps = float(ordered[cut])
    else:
        eps = float(np.percentile(kth, 75))
    return float(max(eps, 1e-3))


def _fit_k(method: str, x: np.ndarray, k: int) -> np.ndarray:
    k = _clamp_k(k, len(x))
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(x)
    if method == "minibatch_kmeans":
        return MiniBatchKMeans(
            n_clusters=k, n_init=3, random_state=RANDOM_STATE
        ).fit_predict(x)
    if method == "hierarchical":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
    if method == "gmm":
        return GaussianMixture(n_components=k, random_state=RANDOM_STATE).fit_predict(x)
    if method == "spectral":
        n_neighbors = min(10, max(2, len(x) - 1))
        return SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            random_state=RANDOM_STATE,
            assign_labels="kmeans",
        ).fit_predict(x)
    if method == "birch":
        return Birch(n_clusters=k).fit_predict(x)
    raise ValueError(f"Unknown k-based method: {method}")


def _fit_mean_shift(x: np.ndarray) -> np.ndarray:
    bandwidth = estimate_bandwidth(
        x,
        quantile=0.3,
    )
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        return MeanShift().fit_predict(x)
    return MeanShift(bandwidth=float(bandwidth)).fit_predict(x)


def choose_k(method: str, x: np.ndarray, k_max: Optional[int] = None) -> Tuple[int, pd.DataFrame]:
    n = len(x)
    upper = int(min(n - 1, max(2, int(round(1.6 * np.sqrt(n))))))
    if k_max is not None:
        upper = int(min(upper, int(k_max)))
    rows = []
    best_k, best_score = 2, -1.0
    for k in range(2, max(3, upper + 1)):
        if k >= n:
            break
        labels = _fit_k(method, x, k)
        score = _silhouette(x, labels)
        rows.append({"k": k, "Silhouette": score})
        if score is not None and score > best_score:
            best_k, best_score = k, score
    return best_k, pd.DataFrame(rows)


def run_algorithm(
    features: pd.DataFrame,
    method: str,
    *,
    n_clusters=3,
    eps=None,
    min_samples: int = 5,
) -> Dict:
    if features is None or features.empty:
        raise ValueError("Not enough records to cluster after filtering.")
    x, index = _clean_matrix(features)
    n = len(x)
    if n < 3:
        raise ValueError("Need at least 3 cluster items after filtering.")

    k_search = pd.DataFrame()
    chosen_k = None

    if method in K_METHODS:
        if n_clusters in (None, "", AUTO_K):
            chosen_k, k_search = choose_k(method, x)
        else:
            chosen_k = _clamp_k(int(n_clusters), n)
        labels = _fit_k(method, x, chosen_k)
    elif method == "dbscan":
        ms = _min_samples(min_samples)
        use_eps = suggest_eps(x, ms) if eps in (None, "", AUTO_EPS) else float(eps)
        labels = DBSCAN(eps=float(use_eps), min_samples=ms).fit_predict(x)
        chosen_k = None
    elif method == "optics":
        ms = _min_samples(min_samples)
        use_eps = suggest_eps(x, ms) if eps in (None, "", AUTO_EPS) else float(eps)
        labels = OPTICS(
            min_samples=ms,
            max_eps=float(use_eps),
            cluster_method="dbscan",
            eps=float(use_eps),
        ).fit_predict(x)
        chosen_k = None
    elif method == "mean_shift":
        labels = _fit_mean_shift(x)
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    labels = np.asarray(labels, dtype=int)
    sil = _silhouette(x, labels)
    n_found = len(set(labels.tolist()) - {-1})
    return {
        "labels": pd.Series(labels, index=index, name="Cluster"),
        "matrix": x,
        "k": chosen_k if chosen_k is not None else n_found,
        "n_clusters": n_found,
        "silhouette": sil,
        "k_search": k_search,
        "noise": int((labels == -1).sum()),
        "density": method in DENSITY_METHODS,
    }
