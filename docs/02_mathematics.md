# 2. The mathematics

This is the core of the project. Everything else (filtering, plotting, the EEG
itself) exists to put this one idea to work on real data:

> **A recording from many sensors is a linear mixture of a smaller number of
> hidden sources. If the sources are statistically independent and not
> Gaussian, the mixture can be undone, up to the order and scale of the
> sources.**

The code that implements every formula here, in plain NumPy, is
[`src/eeg_ica/fastica_numpy.py`](../src/eeg_ica/fastica_numpy.py). It is about
100 lines long and written to be read next to this page.

---

## 2.1 The model: X = A S

Suppose we record `n` electrodes for `T` time samples. Stack the recordings as
the rows of a matrix

```
X  ∈ ℝ^(n × T)        row i = the voltage on electrode i over time
```

The physics of how electricity spreads through brain tissue, skull and scalp is,
at EEG frequencies, **linear and instantaneous** (the quasi-static approximation
of Maxwell's equations). So whatever the sources are (a patch of cortex, the
temporalis muscle in the jaw, the eye), each electrode sees a weighted sum of
them at the same instant:

```
x_i(t) = a_i1 s_1(t) + a_i2 s_2(t) + … + a_im s_m(t)
```

In matrix form:

```
X = A S
    A ∈ ℝ^(n × m)   the mixing matrix (unknown)
    S ∈ ℝ^(m × T)   the source time courses (unknown)
```

Two ways to read A:

* **Column j of A** is the *scalp map* (topography) of source j: how strongly
  source j shows up on each electrode. A jaw muscle has a column with big
  entries at the temple electrodes (T7, T8, FT7…) and near-zero entries
  elsewhere. An occipital alpha source has a smooth column peaking at the back.
* **Row i of A** says how much of each source electrode i picks up.

The goal of **blind source separation** is to recover S (and A) from X alone.
"Blind" because we know neither.

### Why this is not trivially solvable

If we knew A and it were square and invertible, S = A⁻¹X and we would be done.
We do not know A. And for any invertible matrix M,

```
X = A S = (A M)(M⁻¹ S)
```

so infinitely many (A, S) pairs explain the same data. We need an extra
assumption to pick out the right one. ICA's assumption is **statistical
independence** of the rows of S.

---

## 2.2 The assumptions, stated precisely

1. **Linearity and instantaneity.** X = A S with a fixed A. (Justified by
   volume-conduction physics for EEG.)
2. **Stationarity of A.** The sources do not move during the recording. (True
   for a muscle; mostly true for brain sources over minutes.)
3. **Independence.** The source signals s₁(t), …, s_m(t) are mutually
   statistically independent: their joint probability density factorises,
   p(s₁, …, s_m) = p₁(s₁) ⋯ p_m(s_m).
4. **Non-Gaussianity.** At most one source may have a Gaussian distribution.
5. **No more sources than sensors** (m ≤ n), and A has full column rank.

Under these assumptions there is a theorem (Comon, 1994) that ICA recovers S
**up to two unavoidable ambiguities**:

* **Order.** Nothing distinguishes "source 1" from "source 2", so the outputs
  come in an arbitrary order (a permutation P).
* **Scale and sign.** Doubling a source and halving its column of A gives the
  same X. ICA therefore fixes each source to unit variance, and its sign is
  arbitrary.

So what ICA actually returns is W with

```
W A = P Λ        P a permutation matrix, Λ a diagonal scaling matrix
```

Figure [`01_toy_cocktail_party.png`](../figures/01_toy_cocktail_party.png)
shows exactly this: panel 4 is W·A for the toy problem, and it is the identity
matrix to two decimal places (after re-ordering and re-signing).

Neither ambiguity matters for artefact removal: we do not care whether the
muscle is "component 7" or "component 19", only that it is one of them, and we
put it back at its original scale when we rebuild the data.

---

## 2.3 Step 1: centring and whitening (pure linear algebra)

**Centring.** Subtract each row's mean, so E[x] = 0.

**Whitening.** Let C = (1/T) X Xᵀ be the n×n covariance matrix. It is
symmetric and positive semi-definite, so it has an eigen-decomposition

```
C = E D Eᵀ          E orthogonal (eigenvectors), D diagonal (eigenvalues ≥ 0)
```

Define the whitening matrix

```
V = D^(-1/2) Eᵀ        and        Z = V X
```

Then cov(Z) = V C Vᵀ = D^(-1/2) Eᵀ (E D Eᵀ) E D^(-1/2) = I.
The whitened channels are uncorrelated and have unit variance.

**Dimension reduction.** If we keep only the k largest eigenvalues (k < n), Z
has k rows. This is **Principal Component Analysis (PCA)**. In this project we
keep k = 30 of 64 dimensions, which retain 94–99 % of the variance (98 % on average across our 10 subjects). PCA
does two useful things: it removes directions that are mostly noise, and it
makes the ICA problem smaller and better conditioned.

**Why whitening helps.** After whitening, the remaining unknown is only an
**orthogonal** matrix. Proof: the sources have identity covariance (by our
scaling convention), and Z = (V A) S, so

```
I = cov(Z) = (V A) cov(S) (V A)ᵀ = (V A)(V A)ᵀ
```

which says V A is orthogonal. So whitening reduces the search from all
invertible k×k matrices (k² unknowns) to orthogonal ones (k(k−1)/2 unknowns,
i.e. a rotation). Uncorrelatedness, which is second-order statistics, has
done all it can; the last step needs higher-order statistics.

---

## 2.4 Step 2: why "non-Gaussian" is the key

**The Central Limit Theorem, read backwards.** A sum of independent random
variables tends towards a Gaussian. Each electrode is a sum of sources, so the
electrodes look *more Gaussian* than the sources do. Therefore, if we search
over all unit vectors w for the projection y = wᵀz that looks **least
Gaussian**, we land on a single source, not a mix.

**Why Gaussian sources cannot be separated.** If the sources are Gaussian with
identity covariance, the density of z is
p(z) ∝ exp(−‖z‖²/2), which depends only on the length ‖z‖. Every rotation
U leaves ‖Uz‖ = ‖z‖ unchanged, so every rotation of the data looks exactly
the same. There is no "right" rotation to find. Our test suite
(`tests/test_fastica.py::test_gaussian_sources_are_not_identifiable`) and
[`results/01_toy.json`](../results/01_toy.json) confirm this numerically: the
same code that separates the toy sources almost perfectly (Amari index 0.002)
fails on Gaussian sources (Amari index 0.41, where 0 is perfect).

**Measuring non-Gaussianity.** Two standard measures:

* **Kurtosis**, kurt(y) = E[y⁴] − 3 (for unit-variance y). It is 0 for a
  Gaussian, positive for "peaky / heavy-tailed" signals such as bursts of
  muscle activity, negative for "flat" ones such as a square wave.
* **Negentropy**, J(y) = H(y_gauss) − H(y), where H is differential entropy.
  Among all distributions with a given variance the Gaussian has the largest
  entropy, so J ≥ 0 with equality only for a Gaussian. FastICA uses the
  robust approximation

  ```
  J(y) ∝ [ E{G(y)} − E{G(ν)} ]²,      G(u) = log cosh(u),   ν ~ N(0,1)
  ```

---

## 2.5 Step 3: the FastICA fixed-point iteration

We want unit vectors w maximising E{G(wᵀz)} (or minimising it, depending on
the source). Use a Lagrange multiplier for the constraint ‖w‖ = 1. At an
optimum

```
F(w) = E{ z g(wᵀz) } − β w = 0          with g = G' = tanh
```

Apply Newton's method to F. The Jacobian is
E{z zᵀ g'(wᵀz)} − βI. Because z is white, E{z zᵀ} = I, and approximating
E{z zᵀ g'(wᵀz)} ≈ E{z zᵀ} E{g'(wᵀz)} = E{g'(wᵀz)} I, the Jacobian becomes
diagonal and the Newton step simplifies (after multiplying through by a
scalar, which does not change the direction) to

```
w⁺ = E{ z g(wᵀz) } − E{ g'(wᵀz) } w          then   w⁺ ← w⁺ / ‖w⁺‖
```

This is the famous **FastICA update** (Hyvärinen & Oja, 2000). It converges
cubically for kurtosis-type contrasts, which is why it needs so few
iterations (4 iterations for the toy problem).

To find all k components at once we update all rows of U together and then
re-orthogonalise with **symmetric decorrelation**

```
U ← (U Uᵀ)^(-1/2) U
```

which is the orthogonal matrix closest to U (in Frobenius norm) and treats all
rows equally. In code:

```python
Y        = U @ Z
g        = np.tanh(Y)
g_prime  = 1 - g**2
U_new    = (g @ Z.T) / T - np.diag(g_prime.mean(axis=1)) @ U
U_new    = sym_decorrelation(U_new)
```

The final unmixing matrix is W = U V (rotate the whitened data) and the
estimated mixing matrix is Â = W⁺ (pseudo-inverse), which, because U is
orthogonal, equals V⁺ Uᵀ.

---

## 2.6 Step 4: removing the muscle is a projection

Once we have the components

```
Ŝ = W X        (k × T)
X ≈ Â Ŝ        (n × T)
```

we decide which rows of Ŝ are muscle (section 2.7). Let D be the k×k identity
matrix with zeros on the muscle rows. The cleaned data are

```
X_clean = Â D Ŝ = (Â D W) X  =:  Π X
```

Equivalently, X_clean = X − Σ_{j ∈ muscle} â_j ŝ_jᵀ: subtract one rank-one
matrix (scalp map × time course) per muscle component.

The matrix Π = Â D W has a clean linear-algebra description:

* **Π² = Π**, because W Â = I (the unmixing undoes the mixing), so
  Π² = Â D (W Â) D W = Â D² W = Â D W. A matrix with Π² = Π is a
  **projection**.
* Π is generally **not** symmetric, so it is an **oblique** projection, not an
  orthogonal one. It projects onto the span of the kept scalp maps *along* the
  span of the muscle scalp maps.
* Its rank is k minus the number of muscle components.

This matters for interpretation. An orthogonal projection (as in PCA-based
cleaning) would remove everything correlated with the muscle direction, brain
signal included. The oblique projection removes only the muscle **subspace**,
and leaves brain activity whose scalp maps overlap the muscle maps intact,
provided ICA found the right subspaces. This is the precise sense in which
"the muscle part can be modelled and removed".

The project verifies numerically that MNE's `ica.apply` equals
X − Â[:, muscle] Ŝ[muscle] to 15 decimal places
(see `mixing_matrix_channels` in
[`src/eeg_ica/pipeline.py`](../src/eeg_ica/pipeline.py)).

---

## 2.7 Deciding which components are muscle

ICA itself does not label anything; it only separates. Labelling uses the
physics of muscle. MNE's `find_bads_muscle` (Dharmaprani et al., 2016) scores
each component j by multiplying three numbers between 0 and 1:

| Clue | What is measured | Muscle looks like | Formula |
|---|---|---|---|
| Spectral slope | slope b of log-power vs log-frequency, 7–45 Hz | flat or rising (b ≈ 0) vs brain's falling 1/f (b ≈ −1 or less) | σ((b + 0.5)/0.25) |
| Peripheral focus | where the scalp map's weight sits, as a fraction of the head radius | near the rim (temples, jaw, neck) | σ((d − 0.65)/0.1) |
| Smoothness | how smooth the scalp map is, weighted by electrode distance | patchy, focal | 1 − σ((s − 300)/100) |

where σ is the logistic function. The component is flagged as muscle if the
product exceeds threshold³ (threshold 0.5 → product > 0.125). The cube is
there because three scores are multiplied: 0.5 × 0.5 × 0.5 = 0.125.

This is a heuristic, not a theorem. Section 4 of the results and
[`05_limitations.md`](05_limitations.md) discuss how much the outcome depends
on this choice.

---

## 2.8 Measuring success

* **Amari index** (toy problem). For P = |W A|,
  `amari = [Σ_i (Σ_j P_ij / max_j P_ij − 1) + Σ_j (Σ_i P_ij / max_i P_ij − 1)] / (2 n (n−1))`.
  It is 0 exactly when P is a scaled permutation matrix, and approaches 1 as
  separation fails.
* **Relative RMS error** (semi-synthetic test). ‖X_clean − X_true‖_F / ‖X_true‖_F,
  using the Frobenius norm. 0 is perfect.
* **Band power** (real data). Average of the power spectral density in a
  frequency band, estimated with Welch's method (average of |FFT|² over
  2-second windows).
* **Event-related desynchronisation** (real data). The percentage drop of
  8–13 Hz power over motor cortex when the subject moves the opposite hand,
  ERD = 100 (P_move − P_rest) / P_rest. A real brain response that a good
  cleaner must not destroy.

---

## 2.9 Further reading

* A. Hyvärinen and E. Oja (2000). *Independent component analysis: algorithms
  and applications.* Neural Networks 13, 411–430. The clearest introduction;
  sections 2–6 cover everything above.
* P. Comon (1994). *Independent component analysis, a new concept?* Signal
  Processing 36, 287–314. The identifiability theorem.
* A. Hyvärinen, J. Karhunen, E. Oja (2001). *Independent Component Analysis.*
  Wiley. The textbook.
* D. Dharmaprani et al. (2016). *A comparison of independent component analysis
  algorithms and measures to discriminate between EEG and artifact components.*
  IEEE EMBC, 825–828. The muscle-scoring method.
