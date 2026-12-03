"""Step 2: test the pipeline on real EEG where we KNOW the right answer.

For each subject:
  1. Take the real recording and clean it once. Call the result X_true.
     It is real brain-dominated EEG with little muscle left in it.
  2. Add simulated muscle bursts with known scalp maps and time courses:
         X_dirty = X_true + A_m S_m
  3. Run the full pipeline (fresh ICA + automatic muscle detection) on
     X_dirty, giving X_clean.
  4. Compare X_clean with X_true. We also compute an "oracle" answer: the
     best set of components a perfect detector could have chosen (greedy
     search that directly minimises the error against X_true). The gap
     between automatic and oracle shows how much is lost to detection,
     as opposed to the ICA separation itself.

Repeated at three muscle strengths (signal-to-noise ratios).
"""
import json

import numpy as np
import pandas as pd

from eeg_ica import config, data, metrics, pipeline, plotting
from eeg_ica.synthetic import simulate_muscle

SNRS_DB = [-5.0, 0.0, 5.0]      # muscle weaker than / equal to / stronger than EEG
MAX_ORACLE = 12                 # oracle may remove at most this many components


def greedy_oracle(X_dirty, X_true, A_hat, S_hat, max_k=MAX_ORACLE):
    """Pick components one at a time, each time the one that most reduces
    ||X_clean - X_true||. Stop when nothing helps. Uses ground truth, so it
    is only possible in simulation: it is the best case for detection."""
    chosen, X = [], X_dirty.copy()
    best = metrics.rrmse(X, X_true)
    for _ in range(max_k):
        trial = [(metrics.rrmse(X - np.outer(A_hat[:, k], S_hat[k]), X_true), k)
                 for k in range(S_hat.shape[0]) if k not in chosen]
        err, k = min(trial)
        if err >= best:
            break
        best, X = err, X - np.outer(A_hat[:, k], S_hat[k])
        chosen.append(k)
    return chosen, X


rows = []
example = None
for subject in config.SUBJECTS:
    raw = data.load_subject(subject)
    base = pipeline.clean(raw).raw_after            # X_true
    X_true = base.get_data()
    for snr in SNRS_DB:
        dirty, art = simulate_muscle(base, snr_db=snr, seed=subject)
        X_dirty = dirty.get_data()
        ica = pipeline.fit_ica(dirty)
        idx, _ = pipeline.find_muscle(ica, dirty)
        X_auto = pipeline.remove(ica, dirty, idx).get_data()
        A_hat, S_hat = pipeline.contributions(ica, dirty)
        oracle_idx, X_oracle = greedy_oracle(X_dirty, X_true, A_hat, S_hat)
        rows.append({
            "subject": subject, "snr_db": snr,
            "n_auto": len(idx), "n_oracle": len(oracle_idx),
            "n_overlap": len(set(idx) & set(oracle_idx)),
            "rrmse_dirty": metrics.rrmse(X_dirty, X_true),
            "rrmse_auto": metrics.rrmse(X_auto, X_true),
            "rrmse_oracle": metrics.rrmse(X_oracle, X_true),
            "artefact_corr": metrics.correlation(X_dirty - X_auto, art),
            "brain_kept_corr": metrics.correlation(X_auto, X_true),
        })
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
        if subject == config.SUBJECTS[0] and snr == 0.0:
            ch = "T8"
            i = base.ch_names.index(ch)
            # show the 10-second window holding the most added muscle
            sf = int(base.info["sfreq"])
            w = 10 * sf
            energy = np.convolve(art[i] ** 2, np.ones(w), mode="valid")
            s0 = int(np.argmax(energy))
            sl = slice(s0, s0 + w)
            example = (base.times[sl], X_true[i, sl], X_dirty[i, sl], X_auto[i, sl], ch)

df = pd.DataFrame(rows)
df.to_csv(config.RESULTS_DIR / "02_semisynthetic.csv", index=False)
summary = df.drop(columns="subject").groupby("snr_db").agg(["mean", "std"]).round(3)
summary.to_csv(config.RESULTS_DIR / "02_semisynthetic_summary.csv")
(config.RESULTS_DIR / "02_semisynthetic_summary.json").write_text(json.dumps(
    {str(k): v for k, v in df.groupby("snr_db").mean(numeric_only=True).round(3)
     .drop(columns="subject").to_dict(orient="index").items()}, indent=2))
plotting.semisynthetic_summary(df)
plotting.semisynthetic_trace(*example)
print(summary.to_string())
