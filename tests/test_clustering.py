"""Tests for src.clustering against scikit-learn and known answers."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_samples as sk_silhouette_samples

from src.clustering import kmeans, silhouette_samples, silhouette_score, standardize


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [5, 5], [0, 6]])
    return np.vstack([c + rng.normal(scale=0.7, size=(30, 2)) for c in centres])


def test_standardize_gives_zero_mean_unit_variance(blobs):
    z = standardize(blobs * [1, 100])
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0), 1)


def test_recovers_separated_clusters_like_sklearn(blobs):
    ours = kmeans(blobs, 3)
    sk = KMeans(3, n_init=20, random_state=0).fit(blobs)
    assert adjusted_rand_score(ours.labels, sk.labels_) == pytest.approx(1)
    assert ours.inertia == pytest.approx(sk.inertia_)


def test_centres_are_cluster_means_and_labels_ordered(blobs):
    result = kmeans(blobs, 3)
    for j in range(3):
        np.testing.assert_allclose(result.centers[j], blobs[result.labels == j].mean(axis=0))
    assert np.all(np.diff(result.centers[:, 0]) >= 0)


def test_inertia_decreases_with_k(blobs):
    inertias = [kmeans(blobs, k).inertia for k in range(1, 6)]
    assert np.all(np.diff(inertias) < 0)


def test_one_cluster_inertia_is_total_sum_of_squares(blobs):
    assert kmeans(blobs, 1).inertia == pytest.approx(((blobs - blobs.mean(axis=0)) ** 2).sum())


def test_silhouette_matches_sklearn(blobs):
    labels = kmeans(blobs, 3).labels
    np.testing.assert_allclose(silhouette_samples(blobs, labels), sk_silhouette_samples(blobs, labels))
    assert silhouette_score(blobs, labels) > 0.6


def test_invalid_k_raises(blobs):
    with pytest.raises(ValueError):
        kmeans(blobs, 0)
