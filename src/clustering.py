"""k-means clustering, implemented from scratch.

Problem: partition n points x_1..x_n in R^d into k clusters C_1..C_k so as
to minimise the within-cluster sum of squares (inertia)

    W = sum_j sum_{i in C_j} ||x_i - mu_j||^2,   mu_j = mean of cluster j.

Lloyd's algorithm alternates two steps, each of which cannot increase W:

    1. assignment: put every point in the cluster of its nearest centre;
    2. update:     move every centre to the mean of its points (the mean
                   minimises the sum of squared distances to a set).

W is bounded below and there are finitely many partitions, so the algorithm
stops after finitely many iterations, but only at a *local* minimum. We
therefore start from several k-means++ initialisations (Arthur &
Vassilvitskii, 2007) and keep the best solution.

Cluster quality is measured with the silhouette (Rousseeuw, 1987).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KMeansResult:
    """Outcome of k-means: cluster label of each point, centres (k x d),
    inertia W and the number of Lloyd iterations of the best run."""

    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int


def standardize(X: np.ndarray) -> np.ndarray:
    """Centre each column and divide by its standard deviation (ddof = 0).

    k-means uses Euclidean distance, so without standardising, the feature
    with the largest scale would dominate the clustering.
    """
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Matrix D with D[i, j] = ||x_i - c_j||^2, shape (n, k)."""
    return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def kmeans_plus_plus(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ initial centres: the first uniformly at random, each next one
    with probability proportional to its squared distance to the nearest
    centre chosen so far (spreads the starting centres out)."""
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = _squared_distances(X, np.array(centers)).min(axis=1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centers)


def _lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int) -> KMeansResult:
    labels = None
    for iteration in range(1, max_iter + 1):
        new_labels = _squared_distances(X, centers).argmin(axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(len(centers)):
            if np.any(labels == j):          # keep the old centre if a cluster empties
                centers[j] = X[labels == j].mean(axis=0)
    inertia = float(_squared_distances(X, centers)[np.arange(len(X)), labels].sum())
    return KMeansResult(labels, centers, inertia, iteration)


def kmeans(X: np.ndarray, k: int, n_init: int = 50, max_iter: int = 300, seed: int = 0) -> KMeansResult:
    """Best of ``n_init`` runs of Lloyd's algorithm from k-means++ starts.

    Cluster labels are renumbered so that cluster 0 has the smallest centre
    in the first feature, cluster 1 the next, and so on (labels from
    different runs are otherwise arbitrary).
    """
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and the number of points ({len(X)}).")
    rng = np.random.default_rng(seed)
    best = min(
        (_lloyd(X, kmeans_plus_plus(X, k, rng), max_iter) for _ in range(n_init)),
        key=lambda result: result.inertia,
    )
    order = np.argsort(best.centers[:, 0])
    relabel = np.empty(k, dtype=int)
    relabel[order] = np.arange(k)
    return KMeansResult(relabel[best.labels], best.centers[order], best.inertia, best.n_iter)


def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Silhouette s_i = (b_i - a_i) / max(a_i, b_i) of every point.

    a_i: mean distance from i to the other points of its own cluster;
    b_i: smallest mean distance from i to the points of another cluster.
    s_i is near 1 if i is well inside its cluster, near 0 on a border and
    negative if it is closer to another cluster. s_i = 0 for singletons.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    D = np.sqrt(_squared_distances(X, X))
    clusters = np.unique(labels)
    if len(clusters) < 2:
        raise ValueError("The silhouette needs at least two clusters.")
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return s


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette over all points."""
    return float(silhouette_samples(X, labels).mean())
