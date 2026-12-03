"""Step 1: the idea of ICA on three toy signals, with our own FastICA.

* Three known sources are mixed by a random matrix A: X = A S.
* Our from-scratch FastICA (src/eeg_ica/fastica_numpy.py) un-mixes them.
* We check the answer three ways: correlation with the true sources, the
  matrix W A (should be a scaled permutation) and the Amari index.
* Then we show why ICA needs NON-Gaussian sources: with Gaussian sources
  the same code fails, exactly as the theory predicts.
"""
import json

import numpy as np
from sklearn.decomposition import FastICA

from eeg_ica import config, plotting
from eeg_ica.fastica_numpy import amari_index, fastica, match_sources
from eeg_ica.synthetic import toy_sources

S, A, X, t = toy_sources()
S_hat, W, A_hat, n_iter = fastica(X, random_state=1)
order, signs, corr = match_sources(S, S_hat)
S_hat_aligned = S_hat[order] * signs[:, None]
P = (W @ A)[order] * signs[:, None]
P = P / np.abs(P).max(axis=1, keepdims=True)

# Same problem with scikit-learn's FastICA, as an independent check.
sk = FastICA(n_components=3, whiten="unit-variance", random_state=1).fit(X.T)
_, _, corr_sk = match_sources(S, sk.transform(X.T).T)

# Failure case: Gaussian sources. Rotating Gaussian noise leaves it Gaussian,
# so no direction is "less Gaussian" than another and ICA has nothing to find.
rng = np.random.default_rng(0)
amari_gauss = []
amari_nongauss = []
for seed in range(20):
    G = np.random.default_rng(seed).standard_normal((3, 4000))
    A_r = rng.uniform(-1, 1, (3, 3)) + np.eye(3)
    _, W_g, _, _ = fastica(A_r @ G, random_state=seed)
    amari_gauss.append(amari_index(W_g, A_r))
    _, W_n, _, _ = fastica(A_r @ S, random_state=seed)
    amari_nongauss.append(amari_index(W_n, A_r))

out = {
    "iterations": int(n_iter),
    "abs_correlation_numpy_fastica": corr.round(4).tolist(),
    "abs_correlation_sklearn_fastica": corr_sk.round(4).tolist(),
    "amari_index_toy": round(amari_index(W, A), 4),
    "amari_index_nongaussian_mean_of_20": round(float(np.mean(amari_nongauss)), 4),
    "amari_index_gaussian_mean_of_20": round(float(np.mean(amari_gauss)), 4),
    "W_times_A_normalised": P.round(3).tolist(),
}
(config.RESULTS_DIR / "01_toy.json").write_text(json.dumps(out, indent=2))
plotting.toy_demo(t, S, X, S_hat_aligned, P)
print(json.dumps(out, indent=2))
