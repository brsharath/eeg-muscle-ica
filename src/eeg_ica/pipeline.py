"""The cleaning pipeline: filter -> ICA -> find muscle components -> remove.

In matrix language (see docs/02_mathematics.md):

    X      = A S                 the recording is a mixture of sources
    S_hat  = W X                 ICA estimates the sources
    X_clean = A_hat  D  S_hat    rebuild the recording with the muscle
                                 sources switched off (D is the identity
                                 matrix with zeros on the muscle rows)

Removing a component therefore means: delete one column of the mixing
matrix (one scalp map) together with its time course.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mne
import numpy as np

from . import config


def preprocess(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Band-pass 1-75 Hz, notch out 60 Hz mains, average reference.

    * High-pass at 1 Hz: slow drifts (sweat, electrode movement) are large
      and not independent of everything else; they make ICA worse.
    * Notch at 60 Hz: US mains hum would otherwise look like a "source".
    * Average reference: express every channel relative to the mean of all
      channels, the usual convention for ICA on dense EEG.
    """
    raw = raw.copy().pick("eeg")
    raw.filter(config.L_FREQ, config.H_FREQ, fir_design="firwin", verbose="error")
    raw.notch_filter(config.LINE_FREQ, verbose="error")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    return raw


def fit_ica(raw: mne.io.BaseRaw, n_components=None, random_state=None) -> mne.preprocessing.ICA:
    """Fit ICA: learn the unmixing matrix W from the data.

    MNE first whitens the data with PCA and keeps ``n_components``
    directions, then runs FastICA in that reduced space (exactly the steps
    in ``fastica_numpy.py``).
    """
    ica = mne.preprocessing.ICA(
        n_components=n_components or config.N_COMPONENTS,
        method=config.ICA_METHOD,
        rng=config.RANDOM_STATE if random_state is None else random_state,
        max_iter=config.MAX_ITER,
    )
    ica.fit(raw, verbose="error")
    return ica


def find_muscle(ica, raw, threshold=None):
    """Score every component for "looks like muscle" and pick the high scorers.

    MNE's ``find_bads_muscle`` (Dharmaprani et al., 2016) multiplies three
    clues, each scaled to 0..1:

    1. Spectral slope from 7 to 45 Hz. Brain spectra fall steeply (roughly
       1/f); muscle spectra are flat or rising. Positive slope -> muscle.
    2. Peripheral location. Muscles sit around the edge of the head
       (temples, jaw, neck), so their scalp maps peak at the rim.
    3. Spatial smoothness. A brain source seen through the skull produces a
       smooth map; muscle produces a focal, patchy one.
    """
    thr = config.MUSCLE_THRESHOLD if threshold is None else threshold
    idx, scores = ica.find_bads_muscle(
        raw, threshold=thr, l_freq=config.MUSCLE_L_FREQ, h_freq=config.MUSCLE_H_FREQ,
        verbose="error",
    )
    return list(idx), np.asarray(scores)


def remove(ica, raw, exclude) -> mne.io.BaseRaw:
    """Rebuild the recording without the excluded components."""
    return ica.apply(raw.copy(), exclude=list(exclude), verbose="error")


@dataclass
class CleaningResult:
    raw_before: mne.io.BaseRaw
    raw_after: mne.io.BaseRaw
    ica: mne.preprocessing.ICA
    muscle_idx: list
    muscle_scores: np.ndarray
    extra: dict = field(default_factory=dict)


def clean(raw: mne.io.BaseRaw, threshold=None, already_preprocessed=False) -> CleaningResult:
    """The whole pipeline in one call."""
    pre = raw if already_preprocessed else preprocess(raw)
    ica = fit_ica(pre)
    idx, scores = find_muscle(ica, pre, threshold)
    after = remove(ica, pre, idx)
    return CleaningResult(pre, after, ica, idx, scores)


def mixing_matrix_channels(ica) -> np.ndarray:
    """The estimated mixing matrix Â in channel units (n_channels x n_components).

    MNE stores the pieces separately: a per-channel scaling (pre-whitener),
    the PCA directions and the ICA mixing matrix in PCA space. Multiplying
    them gives Â, so that for the fitted data

        X  ≈  Â @ S_hat   (+ the small part outside the kept PCA directions)

    and removing component k is exactly  X_clean = X - Â[:, k] S_hat[k].
    """
    n = ica.n_components_
    return ica.pre_whitener_ * (ica.pca_components_[:n].T @ ica.mixing_matrix_)


def contributions(ica, raw):
    """Return (Â, S_hat): the mixing matrix and component time courses."""
    return mixing_matrix_channels(ica), ica.get_sources(raw).get_data()
