# 3. Method: what the code does, step by step

All tunable numbers are in [`src/eeg_ica/config.py`](../src/eeg_ica/config.py).
The pipeline is in [`src/eeg_ica/pipeline.py`](../src/eeg_ica/pipeline.py).

## 3.1 The three experiments

| Script | Question | Is the right answer known? |
|---|---|---|
| `scripts/01_toy_cocktail_party.py` | Does our own FastICA implementation un-mix signals at all? | Yes, fully (we made the sources and A) |
| `scripts/02_semisynthetic_validation.py` | On realistic EEG, how close does the pipeline get to the true clean signal? | Yes (we add the muscle ourselves) |
| `scripts/03_real_eeg.py` | On real recordings with real muscle, does it remove muscle and keep brain? | No; judged by indirect measures |

This progression, from fully known to unknown, is deliberate. Real EEG has no
ground truth, so a method can only be trusted on real data if it has first
been shown to work where the truth is known.

## 3.2 Loading ([`data.py`](../src/eeg_ica/data.py))

1. Download the EDF files for subjects 1–10, runs 3, 7, 11 with
   `mne.datasets.eegbci.load_data` (about 90 MB, cached in `data/`).
2. Join the three runs into one continuous recording per subject (≈ 375 s).
3. Rename channels to standard names and attach standard electrode positions
   (needed both for scalp maps and for the muscle detector, which uses
   location).

## 3.3 Pre-processing (`pipeline.preprocess`)

| Step | Setting | Why |
|---|---|---|
| Band-pass filter | 1–75 Hz | Slow drifts (< 1 Hz) from sweat and cable movement are large and break ICA's assumptions. 75 Hz is just below the Nyquist frequency of 80 Hz. |
| Notch filter | 60 Hz | US mains interference. |
| Average reference | mean of all channels subtracted | The standard reference for ICA on dense EEG. It makes the data rank-deficient by one, which the PCA step handles. |

## 3.4 ICA (`pipeline.fit_ica`)

| Setting | Value | Why |
|---|---|---|
| Algorithm | FastICA (via MNE / scikit-learn) | The same algorithm as our NumPy version, so the maths in chapter 2 describes exactly what runs. |
| Components | 30 (of 64 channels) | PCA keeps the 30 strongest directions (94–99 % of variance, 98 % on average). A common rule of thumb asks for at least 20·k² samples for k components: 20 × 30² = 18 000; we have 60 000. |
| Random seed | 97 | ICA starts from a random rotation; fixing the seed makes every run identical. |

## 3.5 Muscle detection (`pipeline.find_muscle`)

MNE's `find_bads_muscle` with its default threshold 0.5 (a combined score
above 0.5³ = 0.125). The three criteria (spectral slope, peripheral location,
spatial smoothness) are explained in section 2.7 of the maths chapter. We kept
the library default on purpose rather than tuning it to make our numbers look
good; the effect of changing it is measured in the threshold sweep.

## 3.6 Removal (`pipeline.remove`)

`ica.apply(raw, exclude=muscle_components)`, which computes
X_clean = X − Â[:, muscle] Ŝ[muscle] (verified to machine precision, see
`pipeline.mixing_matrix_channels`).

## 3.7 The semi-synthetic test in detail

Real EEG cannot tell us whether the cleaning was *correct*, only whether it
changed things. So we build a test with a known answer:

1. Clean subject s's recording once. Call the result **X_true**: real EEG with
   little muscle left.
2. Simulate 5 muscle sources:
   * **time courses:** random noise band-passed to 20–75 Hz, multiplied by
     smooth on/off envelopes (Hann windows of 0.3–1.5 s at random times), like
     brief contractions;
   * **scalp maps:** a Gaussian bump (width 3.5 cm) centred on a temporal
     electrode (T7, T8, FT7, FT8, TP8), because muscle field falls off fast
     with distance.
3. Add them: **X_dirty = X_true + A_m S_m**, scaled so that on the most
   affected electrodes the muscle power is −5, 0 or +5 dB relative to the EEG
   (weaker, equal, stronger).
4. Run the **full pipeline from scratch** on X_dirty (new ICA, automatic
   detection) to get X_clean, and compare X_clean with X_true.
5. As a reference, compute an **oracle**: using the known X_true, greedily pick
   the components whose removal most reduces the error. No real detector can
   do this, so it shows the best that this ICA decomposition allows. The gap
   between oracle and automatic tells us how much is lost in *detection*
   rather than *separation*.

## 3.8 Measures on real data

* **Band-power change** (`metrics.band_change_table`): percent change in
  power, before vs after, in theta (4–8 Hz), alpha/mu (8–13 Hz), beta
  (13–30 Hz) and the muscle band (30–55 Hz), for temporal electrodes (over the
  jaw muscles), motor electrodes (C3, C4, C1, C2, Cz) and all electrodes.
  The muscle band stops at 55 Hz to stay clear of the 60 Hz notch.
* **Mu ERD** (`metrics.mu_erd`): 8–13 Hz power in 3-second windows during
  movement vs rest, at C3 for right-hand and C4 for left-hand movement. This is
  a textbook brain response (Pfurtscheller & Lopes da Silva, 1999). If it
  survives cleaning unchanged, the brain signal that matters was kept.
* **Threshold sweep**: the same fitted ICA, with the detection threshold
  varied from 0.3 to 0.9, to show the trade-off between removing muscle and
  keeping brain.

## 3.9 Reproducibility

* Every random step has a fixed seed.
* `requirements.txt` pins the exact library versions used.
* `./run_all.sh` rebuilds the environment, runs the tests, downloads the data
  and regenerates every figure and number. It takes about 2–3 minutes on a
  laptop after the download.

## Reference

* Pfurtscheller, G. and Lopes da Silva, F. H. (1999). Event-related EEG/MEG
  synchronization and desynchronization: basic principles. *Clinical
  Neurophysiology* 110(11), 1842–1857.
