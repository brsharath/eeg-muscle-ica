"""Numbers that tell us whether the cleaning worked.

Two questions matter, and they pull in opposite directions:

1. Did we remove the muscle?      -> high-frequency (30-55 Hz) power should
                                     drop, most of all at temporal electrodes.
2. Did we keep the brain?         -> power in the 8-13 Hz mu band, and the
                                     well-known drop in mu power when a person
                                     moves a hand (event-related
                                     desynchronisation, ERD), should survive.

An aggressive cleaner can win (1) by destroying everything; a timid one can
win (2) by doing nothing. We report both.
"""
from __future__ import annotations

import mne
import numpy as np

from . import config


def band_power(raw: mne.io.BaseRaw, band, picks=None) -> np.ndarray:
    """Mean power spectral density in ``band`` for each picked channel (V^2/Hz).

    Uses Welch's method: chop the signal into 2-second windows, take the FFT
    of each, average the squared magnitudes.
    """
    psd = raw.compute_psd(
        method="welch", fmin=band[0], fmax=band[1], picks=picks,
        n_fft=int(2 * raw.info["sfreq"]), reject_by_annotation=True, verbose="error",
    )
    return psd.get_data().mean(axis=-1)


def percent_change(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return 100.0 * (after - before) / before


def band_change_table(raw_before, raw_after) -> dict:
    """% change in band power for every band, for three channel groups."""
    groups = {
        "temporal": [c for c in config.TEMPORAL_CHANNELS if c in raw_before.ch_names],
        "motor": [c for c in config.MOTOR_CHANNELS if c in raw_before.ch_names],
        "all": raw_before.ch_names,
    }
    out = {}
    for band_name, band in config.BANDS.items():
        b = band_power(raw_before, band)
        a = band_power(raw_after, band)
        for g, chs in groups.items():
            idx = [raw_before.ch_names.index(c) for c in chs]
            # ratio of summed power, so loud channels are not drowned out by
            # quiet ones (and vice versa)
            out[f"{band_name} | {g}"] = float(percent_change(b[idx].sum(), a[idx].sum()))
    return out


def variance_removed(raw_before, raw_after) -> float:
    """Fraction of the total signal variance taken out by the cleaning."""
    xb, xa = raw_before.get_data(), raw_after.get_data()
    return float(1.0 - np.sum(xa**2) / np.sum(xb**2))


def mu_erd(raw: mne.io.BaseRaw, tmin=0.5, tmax=3.5) -> dict:
    """Event-related desynchronisation of the mu rhythm.

    When you move your right hand, the 8-13 Hz "mu" rhythm over the LEFT
    motor cortex (electrode C3) gets weaker, and vice versa for the left hand
    (C4). This is a genuine, textbook brain response, so it is a good check
    that the cleaning has not damaged brain signal.

        ERD% = 100 * (P_move - P_rest) / P_rest     (negative = desynchronisation)
    """
    events, _ = mne.events_from_annotations(
        raw, event_id={"T0": 1, "T1": 2, "T2": 3}, verbose="error")
    epochs = mne.Epochs(raw, events, event_id={"rest": 1, "left": 2, "right": 3},
                        tmin=tmin, tmax=tmax, baseline=None, preload=True,
                        reject_by_annotation=True, verbose="error")

    def mu(cond, ch):
        psd = epochs[cond].compute_psd(method="welch", fmin=8, fmax=13, picks=[ch],
                                       n_fft=int(raw.info["sfreq"]), verbose="error")
        return psd.get_data().mean()

    out = {}
    for hand, ch in (("right", "C3"), ("left", "C4")):
        p_rest, p_move = mu("rest", ch), mu(hand, ch)
        out[f"ERD {hand} hand @ {ch} (%)"] = float(100 * (p_move - p_rest) / p_rest)
    return out


def rrmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Relative root-mean-square error  ||estimate - truth|| / ||truth||."""
    return float(np.linalg.norm(estimate - truth) / np.linalg.norm(truth))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
