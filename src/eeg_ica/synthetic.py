"""Signals with a known answer.

Real EEG has no ground truth: nobody knows exactly how much of a recording is
brain and how much is muscle. So we test the method in two settings where we
*do* know the answer.

1. ``toy_sources``: three simple signals (sine, square wave, noisy bursts)
   mixed by a random matrix. The classic "cocktail party" demonstration.

2. ``simulate_muscle``: realistic muscle bursts (EMG) placed on the real
   electrode positions near the jaw/temples and *added* to real EEG.
   Because we added them ourselves, we know exactly what a perfect cleaning
   would return.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def toy_sources(n_samples: int = 4000, sfreq: float = 200.0, seed: int = 0):
    """Three independent, non-Gaussian sources and a random 3x3 mixing.

    Returns (S, A, X, t) with X = A @ S.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sfreq
    s1 = np.sin(2 * np.pi * 10 * t)                    # "alpha rhythm" (10 Hz)
    s2 = signal.square(2 * np.pi * 1.5 * t)            # slow square wave
    # muscle-like: high-frequency noise switched on in bursts
    envelope = (np.sin(2 * np.pi * 0.4 * t) > 0.3).astype(float)
    b, a = signal.butter(4, [30, 80], btype="band", fs=sfreq)
    s3 = signal.filtfilt(b, a, rng.standard_normal(n_samples)) * envelope
    S = np.vstack([s1, s2, s3])
    S = (S - S.mean(axis=1, keepdims=True)) / S.std(axis=1, keepdims=True)
    A = rng.uniform(-1, 1, size=(3, 3)) + np.eye(3)    # well-conditioned mix
    X = A @ S
    return S, A, X, t


def emg_bursts(n_samples: int, sfreq: float, n_sources: int, seed: int = 0,
               burst_rate: float = 0.25, burst_len: tuple = (0.3, 1.5)):
    """Muscle-like time courses.

    Surface EMG is broadband (roughly 20 Hz to several hundred Hz) and comes
    in bursts when a muscle contracts (chewing, clenching, frowning).
    We make: band-limited noise (20 Hz up to just under Nyquist) x a smooth
    on/off envelope with random burst times and lengths.
    """
    rng = np.random.default_rng(seed)
    nyq = sfreq / 2
    b, a = signal.butter(4, [20 / nyq, min(0.95, 75 / nyq)], btype="band")
    S = np.zeros((n_sources, n_samples))
    for i in range(n_sources):
        carrier = signal.filtfilt(b, a, rng.standard_normal(n_samples))
        env = np.zeros(n_samples)
        n_bursts = rng.poisson(burst_rate * n_samples / sfreq)
        for _ in range(n_bursts):
            start = rng.integers(0, n_samples)
            length = int(rng.uniform(*burst_len) * sfreq)
            stop = min(n_samples, start + length)
            # Hann window: smooth onset and offset, like a real contraction
            env[start:stop] += np.hanning(stop - start) * rng.uniform(0.5, 1.5)
        s = carrier * env
        S[i] = s / (s.std() + 1e-12)
    return S


def muscle_topographies(ch_pos: np.ndarray, ch_names: list[str], centres: list[str],
                        width_m: float = 0.035) -> np.ndarray:
    """Scalp maps for muscle sources: one column per source.

    Muscle sits *outside* the skull, so its electrical field is strongest at
    the electrodes right over it and falls off quickly with distance. We
    model each source's map as a Gaussian bump centred on one electrode:

        a_j(e) = exp(-|pos(e) - pos(centre_j)|^2 / (2 * width^2))

    These columns are the "muscle" part of the mixing matrix A.
    """
    A = np.zeros((len(ch_names), len(centres)))
    for j, c in enumerate(centres):
        d2 = np.sum((ch_pos - ch_pos[ch_names.index(c)]) ** 2, axis=1)
        A[:, j] = np.exp(-d2 / (2 * width_m**2))
    return A


def simulate_muscle(raw, centres=("T7", "T8", "FT7", "FT8", "TP8"),
                    snr_db: float = 0.0, seed: int = 0):
    """Add simulated muscle activity to a copy of ``raw``.

    The contaminated recording is  X_dirty = X_clean + A_m @ S_m , where
    A_m holds the muscle scalp maps and S_m the EMG bursts.

    ``snr_db`` sets the size of the added muscle relative to the EEG, measured
    on the electrodes it hits hardest (0 dB = equal power there).

    Returns (raw_dirty, artefact) where ``artefact`` is A_m @ S_m in volts.
    """
    eeg = raw.get_data()
    sfreq = raw.info["sfreq"]
    ch_names = raw.ch_names
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(ch_names))])
    A_m = muscle_topographies(pos, ch_names, list(centres))
    S_m = emg_bursts(eeg.shape[1], sfreq, len(centres), seed=seed)
    art = A_m @ S_m
    # scale: on the most-affected channels, muscle power vs EEG power = snr_db
    hit = np.argsort(A_m.max(axis=1))[-len(centres) * 2:]
    p_eeg = np.mean(eeg[hit] ** 2)
    p_art = np.mean(art[hit] ** 2)
    art *= np.sqrt(p_eeg / p_art * 10 ** (snr_db / 10))
    import mne

    raw_dirty = mne.io.RawArray(eeg + art, raw.info.copy(), verbose="error")
    raw_dirty.set_annotations(raw.annotations)
    return raw_dirty, art
