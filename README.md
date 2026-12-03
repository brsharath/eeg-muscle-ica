# Removing muscle artefacts from real EEG with Independent Component Analysis

An EEG recording is a **linear mixture** of activity from the brain and from
the muscles of the head: every electrode records a weighted sum of the same
hidden sources,

```
X = A S        X: recordings (64 electrodes × time)
               A: unknown mixing matrix (one column = one source's scalp map)
               S: unknown source signals
```

Muscle activity (from clenching, chewing or tension at the temples) is large
and overlaps the brain in frequency, so it cannot simply be filtered out. This
project estimates the un-mixing matrix with **Independent Component Analysis
(ICA)**, identifies the sources that behave like muscle, removes them, and
rebuilds the recording. It then checks, as carefully as possible, that what
was removed was muscle and what was kept was brain.

The data are real: the PhysioNet EEG Motor Movement/Imagery dataset, 10
people, 64 electrodes, about 6 minutes each of opening and closing their
fists.

![The idea on a toy problem](figures/01_toy_cocktail_party.png)

## Main results

| Experiment | Result |
|---|---|
| **Toy problem** (3 known sources, random mixing) with a from-scratch NumPy FastICA | Sources recovered with correlation 1.000; W·A equals the identity up to order and scale (Amari index 0.002). With Gaussian sources the method fails (Amari index 0.41), exactly as the theory predicts. |
| **Semi-synthetic test** (real EEG + simulated muscle, so the right answer is known) | Error versus the true clean signal reduced by 38–74 % depending on muscle strength. The ICA separation is close to ideal; most of the remaining error comes from flagging a few too many components. |
| **Real EEG, 10 subjects** | 30–55 Hz (muscle-band) power at the temporal electrodes down 64 % on average, and by 60–96 % in 8 of 10 subjects. The brain's own response to hand movement (mu-rhythm desynchronisation) is unchanged: −40.3 % before vs −40.8 % after at C3. |

![Real EEG spectrum before and after](figures/03_S001_psd_temporal.png)

![The brain response survives](figures/04_group_erd.png)

## Results dashboard

Open **[`dashboard/index.html`](dashboard/index.html)** in a browser (double-click it; no
server or internet needed). It walks through the toy demo, the known-answer test and the
real data, and lets you pick any of the 10 subjects and move the muscle-detection
threshold to see what gets removed. Its **Write-ups** tab shows the six chapters below as
formatted pages with chapter navigation. Rebuild it with
`python scripts/04_build_dashboard.py --open`.

## The write-ups

Read in this order:

1. [Background](docs/01_background.md): EEG, why muscle artefacts are a real
   scientific problem, the dataset.
2. [The mathematics](docs/02_mathematics.md): the mixing model, whitening,
   why non-Gaussianity identifies the sources, the FastICA derivation, and why
   removing components is an oblique projection.
3. [Method](docs/03_method.md): every processing step and the reason for it.
4. [Results](docs/04_results.md): all the figures and numbers.
5. [Limitations](docs/05_limitations.md): what this does not show.
6. [Summary and FAQ](docs/06_summary_and_faq.md): the project in one
   paragraph, answers to common questions, and where each formula lives in the code.

## How to run it

Requires Python 3.10 or newer. Everything runs on a laptop in a few minutes.

```bash
./run_all.sh
```

That script creates a virtual environment in `.venv/`, installs the pinned
packages, runs the tests, downloads the data (about 90 MB, into `data/`) and
regenerates every figure in `figures/` and every number in `results/`.

To run steps one at a time:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                                      # 5 tests of the maths, < 1 s
python scripts/00_download_data.py          # data
python scripts/01_toy_cocktail_party.py     # part A, seconds
python scripts/02_semisynthetic_validation.py   # part B, about 1 minute
python scripts/03_real_eeg.py               # part C, under a minute
python scripts/04_build_dashboard.py --open # dashboard, opens in your browser
```

## Project layout

```
eeg-muscle-ica/
├── README.md                 this file
├── docs/                     the write-ups (start here)
├── src/eeg_ica/
│   ├── config.py             every setting in one place
│   ├── fastica_numpy.py      FastICA from scratch, ~100 lines, heavily commented
│   ├── synthetic.py          toy sources and simulated muscle
│   ├── data.py               download and load the PhysioNet data
│   ├── pipeline.py           filter → ICA → detect muscle → remove
│   ├── metrics.py            band power, ERD, error measures
│   ├── plotting.py           all figures
│   └── dashboard_template.html   the dashboard page (data is filled in by script 04)
├── scripts/                  00–04: the experiments and the dashboard, run in order
├── dashboard/index.html      interactive results page (open in a browser)
├── tests/                    checks of the maths
├── figures/                  generated PNGs (figures/subjects/ has one set per person)
├── results/                  generated CSV / JSON
├── requirements.txt          exact package versions used
└── run_all.sh                reproduce everything
```

## Tools

Python 3.14, [MNE-Python](https://mne.tools) 1.13 (EEG handling, filtering,
ICA, muscle scoring), NumPy, SciPy, scikit-learn, pandas, Matplotlib. The core
algorithm is also implemented independently in plain NumPy
(`src/eeg_ica/fastica_numpy.py`) and checked against scikit-learn.

## Data and citations

PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0,
<https://physionet.org/content/eegmmidb/1.0.0/>, Open Data Commons Attribution
License v1.0.

* Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., Wolpaw, J. R.
  (2004). BCI2000: a general-purpose brain-computer interface system. *IEEE
  Transactions on Biomedical Engineering* 51(6), 1034–1043.
* Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet.
  *Circulation* 101(23), e215–e220.
* Hyvärinen, A., Oja, E. (2000). Independent component analysis: algorithms
  and applications. *Neural Networks* 13(4–5), 411–430.
* Dharmaprani, D. et al. (2016). A comparison of independent component
  analysis algorithms and measures to discriminate between EEG and artifact
  components. *IEEE EMBC*, 825–828.
* Gramfort, A. et al. (2013). MEG and EEG data analysis with MNE-Python.
  *Frontiers in Neuroscience* 7, 267.
