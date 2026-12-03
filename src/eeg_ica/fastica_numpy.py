"""FastICA written from scratch in NumPy, meant to be read line by line.

The model
---------
We record ``n`` channels for ``T`` time samples, stacked as a matrix X (n x T).
We assume X is a *linear mixture* of n unknown source signals S (n x T):

    X = A @ S

where A (n x n) is the unknown *mixing matrix*. Column j of A says how
strongly source j shows up on each electrode (its "scalp map").

ICA looks for an *unmixing matrix* W such that

    S_hat = W @ X

has rows that are as statistically independent as possible. If it succeeds,
W is close to inv(A) up to two harmless ambiguities: the order of the rows
(a permutation) and the scale/sign of each row.

The algorithm (Hyvarinen & Oja, 2000)
-------------------------------------
1. Centre:   subtract each channel's mean.
2. Whiten:   find V so that Z = V X has identity covariance (E[z z^T] = I).
             After whitening the remaining unknown is a *rotation* only.
3. Rotate:   find an orthogonal matrix U whose rows w maximise
             non-Gaussianity of w^T z, using the fixed-point update

                 w  <-  E[z g(w^T z)] - E[g'(w^T z)] w

             with g = tanh. All rows are updated together and then made
             orthogonal again with symmetric decorrelation
             U <- (U U^T)^(-1/2) U.
4. Result:   W = U V,  S_hat = W X,  A_hat = pinv(W).

Why non-Gaussianity? By the Central Limit Theorem, a sum of independent
signals is "more Gaussian" than each one alone. So the direction in which
the projected data look *least* Gaussian is the direction of a single source.
"""
from __future__ import annotations

import numpy as np


def centre(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the mean of every row. Returns (centred X, the means)."""
    mean = X.mean(axis=1, keepdims=True)
    return X - mean, mean


def whiten(X: np.ndarray, n_components: int | None = None):
    """PCA whitening.

    Uses the eigen-decomposition of the covariance C = E D E^T.
    The whitening matrix is V = D^(-1/2) E^T, so that cov(V X) = I.
    Keeping only the top ``n_components`` eigenvalues also reduces dimension.

    Returns (Z, V, dewhitening matrix V_inv).
    """
    n, T = X.shape
    C = X @ X.T / T                           # covariance matrix (n x n)
    eigvals, eigvecs = np.linalg.eigh(C)      # ascending order
    order = np.argsort(eigvals)[::-1]         # largest first
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    if n_components is not None:
        eigvals, eigvecs = eigvals[:n_components], eigvecs[:, :n_components]
    V = np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    V_inv = eigvecs @ np.diag(np.sqrt(eigvals))
    return V @ X, V, V_inv


def _sym_decorrelation(U: np.ndarray) -> np.ndarray:
    """Return (U U^T)^(-1/2) U, the closest orthogonal matrix to U."""
    s, E = np.linalg.eigh(U @ U.T)
    return E @ np.diag(1.0 / np.sqrt(s)) @ E.T @ U


def fastica(
    X: np.ndarray,
    n_components: int | None = None,
    max_iter: int = 500,
    tol: float = 1e-6,
    random_state: int | None = 0,
):
    """Estimate independent sources from mixtures.

    Parameters
    ----------
    X : array (n_channels, n_samples)
        The observed mixtures.
    n_components : int, optional
        Number of sources to find (defaults to n_channels).

    Returns
    -------
    S_hat : array (n_components, n_samples)  estimated sources
    W     : array (n_components, n_channels) unmixing matrix,  S_hat = W (X - mean)
    A_hat : array (n_channels, n_components) estimated mixing matrix
    n_iter: int   iterations used
    """
    Xc, _ = centre(X)
    Z, V, V_inv = whiten(Xc, n_components)
    k, T = Z.shape

    rng = np.random.default_rng(random_state)
    U = _sym_decorrelation(rng.standard_normal((k, k)))

    for it in range(1, max_iter + 1):
        Y = U @ Z                                   # current source estimates
        g = np.tanh(Y)                              # g(y)
        g_prime = 1.0 - g**2                        # g'(y)
        U_new = (g @ Z.T) / T - np.diag(g_prime.mean(axis=1)) @ U
        U_new = _sym_decorrelation(U_new)
        # Converged when every new row points the same way as the old one
        # (|cos angle| = 1). The sign does not matter.
        change = np.max(np.abs(np.abs(np.diag(U_new @ U.T)) - 1.0))
        U = U_new
        if change < tol:
            break

    W = U @ V
    S_hat = W @ Xc
    A_hat = V_inv @ U.T     # since U is orthogonal, pinv(U V) = V_inv U^T
    return S_hat, W, A_hat, it


def amari_index(W: np.ndarray, A: np.ndarray) -> float:
    """How far P = W A is from a scaled permutation matrix (0 = perfect).

    If ICA is exactly right, every row and every column of P has one
    non-zero entry. The Amari index measures the leftover "cross-talk",
    normalised to lie in [0, 1].
    """
    P = np.abs(W @ A)
    n = P.shape[0]
    rows = (P / P.max(axis=1, keepdims=True)).sum(axis=1) - 1
    cols = (P / P.max(axis=0, keepdims=True)).sum(axis=0) - 1
    return float((rows.sum() + cols.sum()) / (2 * n * (n - 1)))


def match_sources(S_true: np.ndarray, S_hat: np.ndarray):
    """Pair each true source with its best estimate (ICA scrambles the order).

    Returns (order, signs, correlations): S_hat[order[i]] * signs[i] best
    matches S_true[i], with absolute correlation correlations[i].
    """
    from scipy.optimize import linear_sum_assignment

    k = S_true.shape[0]
    C = np.corrcoef(S_true, S_hat)[:k, k:]
    rows, cols = linear_sum_assignment(-np.abs(C))
    order = cols[np.argsort(rows)]
    corr = C[np.arange(k), order]
    return order, np.sign(corr), np.abs(corr)
