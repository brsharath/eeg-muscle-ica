# 5. Limitations: what this project does not show

A project like this is only convincing if it is honest about where it stops.

## 5.1 About the model

* **X = A S is an approximation.** It assumes the sources are fixed in
  space. A muscle that is used in different ways (clenching vs. chewing)
  or a head that moves can change its scalp map over time, which a single
  mixing matrix cannot capture.
* **More sources than sensors.** Real heads contain far more than 64 sources.
  ICA with 30 components can only find the 30 strongest "directions". Weak
  muscle activity is left mixed into other components, and some components
  will be a blend of brain and muscle. Removing such a blend removes some
  brain too, and keeping it keeps some muscle.
* **Independence is assumed, not tested.** If a brain source and a muscle
  source are genuinely related (for example, motor cortex driving the very
  muscle that contracts), the assumption is violated and ICA may merge them.

## 5.2 About the labelling step

* **The muscle detector is a heuristic.** It multiplies three hand-designed
  scores with hand-chosen cut-offs. In the semi-synthetic test it found every
  muscle component the oracle needed but also flagged 3–4 extra components on
  average, and that over-detection accounts for most of the remaining error.
* **Threshold sensitivity.** Moving the threshold from 0.5 to 0.8 halves the
  number of components removed and changes the conclusions about mu power
  (section 4.C4). We kept the library default to avoid tuning to our own
  results, but a careful study would choose the threshold on separate data.
* **Some subjects lose a lot.** In S6 and S9, 20 and 26 of 30 components
  were flagged and 43–49 % of the variance was removed. Even though the mu
  response survived, removing that much should make anyone cautious, and in
  practice an expert would inspect those components by eye.
* **Removal can add power elsewhere.** In subject 1, 30–55 Hz power *rose* in
  a frontal patch after cleaning (figure `03_S001_topomap_gamma.png`), and in
  S4 and S10 it rose slightly at the temples. Removing a component is an
  oblique projection (section 2.6), and when the removed component is not
  purely muscle, subtracting it can raise power on electrodes where it was
  partly cancelling other activity.

## 5.3 About the evidence

* **No ground truth on real data.** Parts C1–C4 show that high-frequency
  power at the temples goes down and a known brain response stays the same.
  That is consistent with correct cleaning but does not prove it. Only the
  semi-synthetic test has a true answer, and there the "clean" reference was
  itself produced by the same pipeline, so the test may favour the method.
* **Simulated muscle is simpler than real muscle.** Our simulated sources have
  fixed Gaussian-shaped scalp maps and band-limited noise time courses. Real
  EMG has more complex spatial patterns and spectra.
* **Sampling rate.** The data are sampled at 160 Hz, so we only see up to
  80 Hz. Muscle activity extends well above 100 Hz; with a higher sampling rate
  the spectral criterion would be more reliable.
* **Ten subjects, one task.** Larger and more varied data would be needed for
  general claims.
* **Only one ICA algorithm.** FastICA was chosen because it is the easiest to
  derive and explain. Extended Infomax, AMICA or Picard are often preferred for
  EEG and might separate muscle differently.

## 5.4 What would come next

1. Compare against other methods, for example canonical correlation analysis
   (BSS-CCA, which uses the fact that muscle has low autocorrelation) and
   regression or filtering approaches.
2. Choose the detection threshold by cross-validation on held-out subjects,
   or replace the heuristic with a trained classifier such as ICLabel.
3. Use a dataset with a higher sampling rate and with recorded EMG on the
   jaw, which would give a real (not simulated) reference for the muscle.
4. Study the conditioning of the estimated mixing matrix Â and how the
   number of components and the amount of data affect the stability of the
   decomposition (for example, by repeating ICA with different seeds).
