# 6. Summary and FAQ

A short summary of the whole project, answers to common questions, and a map
from the maths to the code.

## 6.1 The project in one paragraph

EEG records brain activity, but every electrode also picks up muscle activity
from the jaw and temples. That muscle activity overlaps the brain in
frequency, so filtering cannot remove it. This project models the recording
as a linear mixture, X = A S, and uses Independent Component Analysis to
estimate the un-mixing matrix. FastICA is implemented from scratch to show
exactly how it works. The pipeline is first tested on real EEG with muscle
added on purpose, so the right answer is known, and then applied to real
recordings from ten people. It removes about two-thirds of the muscle-band
power at the temples while leaving the brain's response to hand movement
unchanged. The main weakness is not the ICA separation itself but the step
that decides which components are muscle.

## 6.2 The argument in five steps

1. **The model.** Each of the 64 electrodes is a weighted sum of hidden
   sources. Columns of A are scalp maps. Recovering S without knowing A is
   under-determined, because X = (AM)(M⁻¹S) for any invertible M.
2. **The extra assumption.** Sources are independent and non-Gaussian. By
   the Central Limit Theorem, mixtures are more Gaussian than sources, so the
   least-Gaussian projections are the sources. Gaussian sources cannot be
   separated because their density is rotation-invariant, and the project
   confirms this numerically.
3. **The algorithm.** Whiten with the eigen-decomposition of the covariance
   (after which only a rotation is unknown), then find the rotation with the
   FastICA fixed-point iteration, a simplified Newton step.
4. **The removal.** Rebuild the data with the muscle components switched off:
   X_clean = Â D W X. The matrix Â D W is idempotent, so it is a projection,
   and an oblique rather than orthogonal one, which is why brain activity
   overlapping the muscle directions is kept.
5. **The evidence.** Toy problem: near-perfect recovery. Semi-synthetic test:
   error reduced by 38–74 %, with separation close to ideal and over-detection
   the main remaining error. Real data: −64 % muscle-band power at the
   temples, mu ERD unchanged (−40.3 % → −40.8 %).

## 6.3 Frequently asked questions

### About the problem

**What is an "artefact" in EEG?**
Anything in the recording that does not come from the brain. The main ones
are muscle activity, eye blinks and movements, the heartbeat, mains
electricity and loose electrodes. This project deals with muscle, which is
the hardest to remove.

**Why can't you just filter out frequencies above 20 Hz?**
Because brain activity also lives there (beta and gamma rhythms), and
muscle activity also leaks below 20 Hz. A filter separates by frequency; ICA
separates by *source*, which is what is needed here.

**Does this also work for eye blinks?**
Yes, ICA is widely used for eye artefacts too, and they are usually easier:
blinks are large, slow and always appear at the front of the head. This
project removes only muscle components so that its results are about one
thing.

### About the mathematics

**Why ICA and not PCA?**
PCA finds *uncorrelated* directions of maximum variance, and they are always
orthogonal. Brain and muscle scalp maps are not orthogonal, so PCA mixes them.
Uncorrelatedness only uses second-order statistics (covariances) and pins the
answer down only up to a rotation. ICA uses higher-order statistics
(non-Gaussianity) to fix that rotation. In this project PCA is the *first*
step (whitening), and ICA finishes the job.

**What does "independent" mean? Is it the same as uncorrelated?**
Independent means the joint density factorises: p(s₁, s₂) = p(s₁) p(s₂).
Uncorrelated only means E[s₁s₂] = E[s₁]E[s₂]. Independence implies
uncorrelatedness, but not the other way round. Example: s uniform on
[−1, 1] and s² are uncorrelated but obviously dependent.

**Why is the answer only unique up to order and scale?**
Because A S = (A P⁻¹Λ⁻¹)(Λ P S) for any permutation P and diagonal scaling
Λ, and the reordered, rescaled sources are just as independent. It does not
matter for cleaning: we only need to know which components to drop, and they
are put back at their original scale when the data are rebuilt.

**Why does ICA fail on Gaussian signals?**
A cloud of Gaussian data, once whitened, looks exactly the same from every
direction, so no rotation is better than another and there is nothing for ICA
to find. The project checks this: on Gaussian sources the separation error
(Amari index) is 0.41, against 0.002 for non-Gaussian ones.

**Why does FastICA converge so fast?**
It is derived as an approximate Newton method on a constrained optimisation
problem, and for the kurtosis contrast it converges cubically. On the toy
problem it took 4 iterations.

**What does "removing a component is a projection" mean?**
The cleaning matrix Π = Â D W satisfies Π² = Π: cleaning already-cleaned
data changes nothing. Π is not symmetric, so it is an *oblique* projection: it
removes the muscle directions without removing everything correlated with
them. See section 2.6.

### About the method and results

**How do you know you removed muscle and not brain?**
On real data you can never be completely certain, because there is no ground
truth. That is why the project uses a semi-synthetic test where the answer is
known, and checks a known brain response (the mu ERD) on real data. It also
reports where the method goes wrong: over-detection, and two subjects where a
large share of the signal was removed.

**How does the program decide which components are muscle?**
Each component gets a score from three clues: a flat or rising spectrum
(brain spectra fall with frequency), a scalp map concentrated at the edge of
the head, and a patchy rather than smooth map. Components scoring above a
threshold are removed. See section 2.7.

**Why 30 components out of 64 electrodes?**
PCA shows that 30 directions hold 94–99 % of the variance, and fewer
components need less data to estimate reliably. A common rule of thumb asks
for at least 20 · k² samples for k components (18 000 for k = 30); each
subject has 60 000.

**Why use the default threshold of 0.5 when 0.8 looks gentler?**
Choosing the threshold after looking at the results would be tuning the
method to the test data. The default is reported as the main result, and the
effect of other thresholds is shown separately (section 4.C4).

**Can I run it on my own EEG data?**
Yes, if it can be loaded into MNE-Python with electrode positions. Replace
`data.load_subject` with your own loader, check the line frequency (50 Hz in
most of the world, 60 Hz in the Americas) and the filter limits in
`config.py`, and run the pipeline.

**How long does it take to run?**
About 4 minutes for everything on a laptop, including the 90 MB download.
The ICA for one subject takes a few seconds.

**Does it work in real time?**
Not as written. ICA is fitted on the whole recording at once. Real-time use
would need the un-mixing matrix to be learned beforehand or updated
online.

**What would improve it?**
A better labelling step (a trained classifier or a threshold chosen on
held-out subjects), data sampled faster than 160 Hz, a recorded muscle
reference, and a comparison with other methods such as BSS-CCA. See
section 5.4.

## 6.4 How the code maps to the maths

| Idea | Where in the code |
|---|---|
| X = A S, toy sources | `src/eeg_ica/synthetic.py::toy_sources` |
| Centring and whitening (eigen-decomposition) | `fastica_numpy.py::centre`, `whiten` |
| FastICA fixed-point update | `fastica_numpy.py::fastica` (the `for` loop) |
| Symmetric decorrelation (U Uᵀ)^(−1/2) U | `fastica_numpy.py::_sym_decorrelation` |
| Amari index | `fastica_numpy.py::amari_index` |
| Muscle as columns of A (scalp maps) | `synthetic.py::muscle_topographies` |
| X_dirty = X_true + A_m S_m | `synthetic.py::simulate_muscle` |
| Estimated mixing matrix Â in channel units | `pipeline.py::mixing_matrix_channels` |
| Muscle score (slope × focus × smoothness) | `pipeline.py::find_muscle` |
| X_clean = X − Â_muscle Ŝ_muscle | `pipeline.py::remove` |
| Band power, ERD, error | `metrics.py` |
