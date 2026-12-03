"""Checks of the maths, runnable in a few seconds with `pytest`."""
import numpy as np

from eeg_ica.fastica_numpy import amari_index, fastica, match_sources, whiten
from eeg_ica.synthetic import muscle_topographies, toy_sources


def test_whitening_gives_identity_covariance():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 4)) @ rng.standard_normal((4, 5000))
    X -= X.mean(axis=1, keepdims=True)
    Z, _, _ = whiten(X)
    np.testing.assert_allclose(Z @ Z.T / Z.shape[1], np.eye(4), atol=1e-10)


def test_fastica_recovers_toy_sources():
    S, A, X, _ = toy_sources()
    S_hat, W, A_hat, _ = fastica(X, random_state=1)
    _, _, corr = match_sources(S, S_hat)
    assert corr.min() > 0.99
    assert amari_index(W, A) < 0.02


def test_unmixing_times_mixing_is_identity():
    S, A, X, _ = toy_sources()
    _, W, A_hat, _ = fastica(X, random_state=1)
    np.testing.assert_allclose(W @ A_hat, np.eye(3), atol=1e-8)


def test_gaussian_sources_are_not_identifiable():
    """ICA should FAIL on Gaussian sources: a theorem, not a bug."""
    rng = np.random.default_rng(1)
    scores = []
    for seed in range(10):
        A = rng.uniform(-1, 1, (3, 3)) + np.eye(3)
        G = np.random.default_rng(seed).standard_normal((3, 4000))
        _, W, _, _ = fastica(A @ G, random_state=seed)
        scores.append(amari_index(W, A))
    assert np.mean(scores) > 0.1


def test_muscle_topography_peaks_at_centre():
    pos = np.array([[0, 0, 0], [0.03, 0, 0], [0.1, 0, 0]], float)
    A = muscle_topographies(pos, ["a", "b", "c"], ["a"])
    assert A[0, 0] == 1.0 and A[0, 0] > A[1, 0] > A[2, 0]
