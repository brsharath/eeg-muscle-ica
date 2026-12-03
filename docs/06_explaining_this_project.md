# 6. How to explain this project

A guide for presenting this work in a statement of purpose, an interview or
a conversation with a professor. It assumes you have read chapters 1–5.

## 6.1 The 30-second version

> EEG records brain activity, but every electrode also picks up muscle
> activity from the jaw and temples, and that muscle overlaps the brain in
> frequency, so filtering cannot remove it. I modelled the recording as a
> linear mixture, X = A S, and used Independent Component Analysis to estimate
> the un-mixing matrix. I implemented FastICA from scratch to understand it,
> validated the pipeline on real EEG with muscle I added myself so I knew the
> right answer, and then applied it to real recordings from ten people. It
> removed about two-thirds of the muscle-band power at the temples while
> leaving the brain's response to hand movement unchanged. The main weakness
> I found is not the ICA separation but the step that decides which
> components are muscle.

## 6.2 The 2-minute version, in five steps

1. **The model.** Each of the 64 electrodes is a weighted sum of hidden
   sources. Columns of A are scalp maps. Recovering S without knowing A is
   under-determined, because X = (AM)(M⁻¹S) for any invertible M.
2. **The extra assumption.** Sources are independent and non-Gaussian. By
   the Central Limit Theorem, mixtures are more Gaussian than sources, so the
   least-Gaussian projections are the sources. Gaussian sources cannot be
   separated because their density is rotation-invariant, and I confirmed
   this numerically.
3. **The algorithm.** Whiten with the eigen-decomposition of the covariance
   (after which only a rotation is unknown), then find the rotation with the
   FastICA fixed-point iteration, a simplified Newton step.
4. **The removal.** Rebuild the data with the muscle components switched off:
   X_clean = Â D W X. The matrix Â D W is idempotent, so it is a projection,
   and an oblique rather than orthogonal one, which is why brain activity
   overlapping the muscle directions is kept.
5. **The evidence.** Toy problem: perfect recovery. Semi-synthetic: error
   reduced 38–74 %; separation near-perfect, over-detection the main error.
   Real data: −64 % muscle-band power at the temples, mu ERD unchanged
   (−40.3 % → −40.8 %).

## 6.3 Questions you should be ready for

**Why ICA and not PCA?**
PCA finds *uncorrelated* directions of maximum variance, and they are always
orthogonal. Brain and muscle scalp maps are not orthogonal, so PCA mixes them.
Uncorrelatedness only uses second-order statistics (covariances); it pins down
the answer only up to a rotation. ICA uses higher-order statistics
(non-Gaussianity) to fix that rotation. In this project PCA is the *first*
step (whitening), and ICA finishes the job.

**Why can't you just filter out frequencies above 20 Hz?**
Because brain activity also lives there (beta and gamma rhythms), and
muscle also leaks below 20 Hz. ICA separates by *source*, not by frequency.

**What does "independent" mean, exactly? Is it the same as uncorrelated?**
Independent means the joint density factorises: p(s₁, s₂) = p(s₁) p(s₂).
Uncorrelated only means E[s₁s₂] = E[s₁]E[s₂]. Independence implies
uncorrelatedness, but not the other way round. Example: s uniform on
[−1, 1] and s² are uncorrelated but obviously dependent.

**Why is the answer only unique up to order and scale?**
Because A S = (A P⁻¹Λ⁻¹)(Λ P S) for any permutation P and diagonal Λ, and the
reordered, rescaled sources are just as independent. It doesn't matter for
cleaning: we only need to know which components to drop.

**How do you know you removed muscle and not brain?**
On real data you can never be certain: there is no ground truth. That is why
I built the semi-synthetic test (where I know the answer) and used the mu ERD
(a known brain response) as a check on real data. I also found where it goes
wrong: over-detection, and in two subjects it removed a large share of the
variance.

**Why does FastICA converge so fast?**
It is derived as an approximate Newton method on a constrained optimisation
problem, and for the kurtosis contrast it converges cubically. On the toy
problem it took 4 iterations.

**What would you do with more time?** (see 5.4)
Compare with BSS-CCA, choose the threshold on held-out subjects, and study the
stability of the estimated mixing matrix under different random starts and
amounts of data, which is a question about the conditioning of Â.

## 6.4 What you can honestly claim, and what you should not

| You can say | Avoid saying |
|---|---|
| "I implemented FastICA from first principles and verified it against scikit-learn." | "I developed a new algorithm." |
| "I validated the pipeline with a semi-synthetic test where the answer is known." | "I proved the method removes muscle from real EEG." |
| "On ten subjects it removed about two-thirds of the muscle-band power at the temples while preserving the movement-related mu response." | "It removes all muscle artefacts." |
| "I found that most of the remaining error comes from the component-labelling heuristic, not the separation." | "ICA solves the muscle problem." |
| "I used MNE-Python for the EEG pipeline and wrote the core algorithm myself." | Anything suggesting the whole code base is written from scratch. |

## 6.5 How the code maps to the maths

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

## 6.6 Exercises to make it your own

Working through these is the fastest way to be able to defend the project.

1. Run `pytest -v` and read each test. Then break `whiten` (for example,
   forget the `1/sqrt`) and see which tests fail, and why.
2. In `01_toy_cocktail_party.py`, replace the square wave with Gaussian noise.
   Do the other two sources still separate? (Theory: yes, one Gaussian source
   is allowed.) Then replace two sources with Gaussian noise.
3. Prove on paper that Π = Â D W satisfies Π² = Π when W Â = I.
4. Change `N_COMPONENTS` in `config.py` to 15 and 45 and re-run
   `03_real_eeg.py`. What happens to the number of flagged components and the
   ERD?
5. Change `MUSCLE_THRESHOLD` to 0.8 and re-run both scripts 02 and 03. Does
   the semi-synthetic error go down? Is that a fair way to choose the
   threshold? (Hint: what data did you use to decide?)
