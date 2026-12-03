# 1. Background: what problem are we solving?

## 1.1 EEG in one paragraph

Electroencephalography (EEG) records the brain's electrical activity with
electrodes on the scalp. When millions of neurons in a patch of cortex fire in
step, they produce a tiny voltage (a few to a few tens of microvolts) that
spreads through the brain, skull and skin and reaches every electrode. EEG is
cheap, safe, portable and fast (it follows the brain millisecond by
millisecond), which is why it is used for epilepsy diagnosis, sleep studies,
brain–computer interfaces and neuroscience research.

## 1.2 The problem: the recording is not only brain

An electrode cannot tell where a voltage came from. Anything electrical near
the head ends up in the recording, and some of it is much larger than the
brain signal:

| Source | Typical size | Where it shows | Frequency |
|---|---|---|---|
| Brain (cortex) | 10–100 µV | everywhere, smooth patterns | mostly < 30 Hz, falling roughly as 1/f |
| **Muscle (EMG)**: jaw clenching, chewing, frowning, neck tension | up to several hundred µV | edges of the head: temples, forehead, neck | broadband, 20 Hz to > 100 Hz |
| Eye blinks and movements | 100–500 µV | forehead | < 5 Hz |
| Heart (ECG) | small | side/back of the head | ~1 Hz pulses |
| Mains electricity | variable | everywhere | exactly 50 or 60 Hz |

**Muscle is the hardest of these to deal with**, for three reasons:

1. **It overlaps the brain in frequency.** Eye artefacts sit below 5 Hz and
   mains hum sits at one frequency, so a filter can remove them. Muscle
   activity is spread from about 20 Hz upwards, exactly where the beta
   (13–30 Hz) and gamma (> 30 Hz) brain rhythms live. A filter that removes the
   muscle removes those rhythms too.
2. **It is large and common.** Even a relaxed person produces some muscle
   activity at the temples. Talking, chewing or clenching produces a lot.
3. **It is easy to mistake for brain activity.** Published studies have
   reported "gamma-band brain responses" that later turned out to be tiny eye
   or jaw muscle movements (Yuval-Greenberg et al., 2008; Whitham et al.,
   2007). Getting muscle out of EEG is therefore a scientific problem, not just
   a cosmetic one.

## 1.3 The idea: un-mix the signals

Every electrode records a weighted sum of the same set of hidden sources:
some in the brain, some in the muscles. With 64 electrodes we have 64
different weighted sums of those sources. That is a system of linear
equations, X = A S, and the question becomes a linear-algebra question:
**can we recover the sources S from the mixtures X without knowing the
weights A?**

Independent Component Analysis (ICA) says yes, provided the sources are
statistically independent and not Gaussian. Once the sources are separated,
the muscle sources can be recognised (they have a characteristic spectrum and
scalp location), deleted, and the recording rebuilt without them. Chapter
[2. The mathematics](02_mathematics.md) explains how and why this works.

An everyday analogy is the **cocktail-party problem**: several people talk at
once, several microphones each record a different mix of their voices, and we
want each voice separately. ICA solves exactly that problem;
[`figures/01_toy_cocktail_party.png`](../figures/01_toy_cocktail_party.png)
shows it working on three toy "voices".

## 1.4 The data

We use the **PhysioNet EEG Motor Movement/Imagery Dataset** (EEGMMIDB;
Schalk et al., 2004; Goldberger et al., 2000):

* 109 healthy volunteers; we use the first 10.
* 64 electrodes in the international 10-10 layout, 160 samples per second.
* We use runs 3, 7 and 11 (**motor execution**). A target appears on the left
  or right of a screen and the person opens and closes the matching fist until
  it disappears (about 4 seconds), then rests. Each run lasts 2 minutes, so we
  have about 6 minutes of data per person.
* The recording marks each period as rest (T0), left fist (T1) or right fist
  (T2). We use these marks to check that a real brain response survives the
  cleaning (see chapter 4).

Why this dataset: it is free, widely used, needs no registration, has enough
electrodes for ICA to work well, and its task involves real movement, so it
contains genuine muscle activity rather than artefacts added for the purpose.

License: the dataset is published on PhysioNet under the Open Data Commons
Attribution License v1.0. Please cite Schalk et al. (2004) and Goldberger et
al. (2000) when using it.

## 1.5 What this project sets out to show

1. That the linear mixing model X = A S, and ICA's solution to it, can be
   implemented from first principles and works on a problem with a known
   answer (chapter 4, part A).
2. That on **real EEG with muscle added in a controlled way**, the pipeline
   recovers the clean signal much more closely than doing nothing, and how
   close it gets to the best possible choice of components (part B).
3. That on **real EEG with real muscle activity**, the pipeline removes
   high-frequency muscle power at the temples while preserving a genuine brain
   response (part C).
4. Where the method's limits are (chapter 5).

## References

* Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
  *Circulation* 101(23), e215–e220.
* Schalk, G. et al. (2004). BCI2000: a general-purpose brain-computer interface
  system. *IEEE Trans. Biomed. Eng.* 51(6), 1034–1043.
* Whitham, E. M. et al. (2007). Scalp electrical recording during paralysis:
  quantitative evidence that EEG frequencies above 20 Hz are contaminated by
  EMG. *Clinical Neurophysiology* 118(8), 1877–1888.
* Yuval-Greenberg, S. et al. (2008). Transient induced gamma-band response in
  EEG as a manifestation of miniature saccades. *Neuron* 58(3), 429–441.
