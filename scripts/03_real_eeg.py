"""Step 3: clean the real recordings of all subjects and measure the effect.

For every subject:
  * pre-process, fit ICA, score components, remove the muscle ones;
  * measure band power before/after for temporal and motor electrodes;
  * measure the mu-rhythm movement response (ERD) before/after;
  * sweep the detection threshold to show the removal/preservation trade-off.

For every subject we also draw detailed figures (figures/subjects/SXXX/, used by
the dashboard); subject 1's are also copied to figures/ for the write-ups.
"""
import json

import numpy as np
import pandas as pd

from eeg_ica import config, data, metrics, pipeline, plotting

EXAMPLE_SUBJECT = 1
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def example_figures(subject, res, prefix):
    """Draw the detailed figures for one subject; return spectra for the dashboard."""
    pre, post, ica = res.raw_before, res.raw_after, res.ica
    tag = f"S{subject:03d}"
    out = lambda kind: f"{prefix}03_{tag}_{kind}.png"  # noqa: E731
    spectra = {}
    plotting.muscle_scores(res.muscle_scores, res.muscle_idx, config.MUSCLE_THRESHOLD,
                           subject, out("muscle_scores"))
    plotting.ica_component_maps(ica, res.muscle_idx, subject, out("component_maps"))

    for group, chs in [("temporal", config.TEMPORAL_CHANNELS), ("motor", config.MOTOR_CHANNELS)]:
        kw = dict(method="welch", fmin=1, fmax=75, picks=chs, n_fft=320, verbose="error")
        sb, sa = pre.compute_psd(**kw), post.compute_psd(**kw)
        spectra["freqs"] = sb.freqs.round(2).tolist()
        spectra[f"{group}_before"] = (sb.get_data().mean(0) * 1e12).round(5).tolist()
        spectra[f"{group}_after"] = (sa.get_data().mean(0) * 1e12).round(5).tolist()
        plotting.psd_before_after(
            sb.freqs, sb.get_data().mean(0), sa.get_data().mean(0),
            f"Subject {subject}: average spectrum of {group} electrodes",
            out(f"psd_{group}"))

    # 6-second window with the most 30-55 Hz power on temporal channels
    show = ["FT7", "T7", "TP7", "FT8", "T8", "TP8", "C3", "Cz", "C4"]
    hf = pre.copy().pick(config.TEMPORAL_CHANNELS).filter(30, 55, verbose="error").get_data()
    sf = int(pre.info["sfreq"])
    w = 6 * sf
    s0 = int(np.argmax(np.convolve((hf**2).sum(0), np.ones(w), mode="valid")))
    sl = slice(s0, s0 + w)
    plotting.trace_before_after(
        pre.times[sl], pre.get_data(picks=show)[:, sl], post.get_data(picks=show)[:, sl], show,
        f"Subject {subject}: the 6 s with the most muscle activity, before (orange) and after (blue)",
        out("traces"))

    pb = metrics.band_power(pre, config.MUSCLE_BAND)
    pa = metrics.band_power(post, config.MUSCLE_BAND)
    plotting.topomap_band_change(pre.info, pb, pa, "30-55 Hz", subject, out("topomap_gamma"))
    pb = metrics.band_power(pre, config.BRAIN_BAND)
    pa = metrics.band_power(post, config.BRAIN_BAND)
    plotting.topomap_band_change(pre.info, pb, pa, "8-13 Hz", subject, out("topomap_mu"))
    return spectra


rows, sweep, dash = [], [], {}
for subject in config.SUBJECTS:
    raw = data.load_subject(subject)
    res = pipeline.clean(raw)
    pre, post = res.raw_before, res.raw_after
    row = {"subject": subject, "n_components": res.ica.n_components_,
           "n_muscle": len(res.muscle_idx), "muscle_idx": " ".join(map(str, res.muscle_idx)),
           "variance_removed_%": 100 * metrics.variance_removed(pre, post)}
    row.update(metrics.band_change_table(pre, post))
    row.update({f"before {k}": v for k, v in metrics.mu_erd(pre).items()})
    row.update({f"after {k}": v for k, v in metrics.mu_erd(post).items()})
    rows.append(row)
    print(f"S{subject:02d}: {row['n_muscle']:2d} muscle comps, "
          f"30-55 Hz temporal {row['gamma/EMG (30-55 Hz) | temporal']:+.1f}%, "
          f"mu motor {row['alpha/mu (8-13 Hz) | motor']:+.1f}%")

    # threshold sweep (re-uses the same ICA; only the selection changes)
    tchs = config.TEMPORAL_CHANNELS
    mchs = config.MOTOR_CHANNELS
    g_b = metrics.band_power(pre, config.MUSCLE_BAND, tchs).sum()
    m_b = metrics.band_power(pre, config.BRAIN_BAND, mchs).sum()
    for th in THRESHOLDS:
        idx = [i for i, s in enumerate(res.muscle_scores) if s > th**3]
        cl = pipeline.remove(res.ica, pre, idx)
        sweep.append({
            "subject": subject, "threshold": th, "n_removed": len(idx),
            "gamma_temporal": metrics.percent_change(
                g_b, metrics.band_power(cl, config.MUSCLE_BAND, tchs).sum()),
            "mu_motor": metrics.percent_change(
                m_b, metrics.band_power(cl, config.BRAIN_BAND, mchs).sum()),
        })

    spectra = example_figures(subject, res, f"subjects/S{subject:03d}/")
    if subject == EXAMPLE_SUBJECT:
        example_figures(subject, res, "")
    dash[subject] = {"scores": np.round(res.muscle_scores, 4).tolist(), **spectra}

df = pd.DataFrame(rows)
df.to_csv(config.RESULTS_DIR / "03_real_eeg_per_subject.csv", index=False)
sw = pd.DataFrame(sweep)
sw.to_csv(config.RESULTS_DIR / "03_threshold_sweep.csv", index=False)

num = df.drop(columns=["subject", "muscle_idx"])
summary = pd.DataFrame({"mean": num.mean(), "std": num.std(), "min": num.min(),
                        "max": num.max()}).round(2)
summary.to_csv(config.RESULTS_DIR / "03_real_eeg_summary.csv")
(config.RESULTS_DIR / "03_real_eeg_summary.json").write_text(
    json.dumps(summary.to_dict(orient="index"), indent=2))
(config.RESULTS_DIR / "03_threshold_sweep_mean.json").write_text(
    sw.groupby("threshold").mean(numeric_only=True).drop(columns="subject").round(2)
    .to_json(orient="index", indent=2))

(config.RESULTS_DIR / "03_dashboard_data.json").write_text(json.dumps(dash))
plotting.group_band_changes(df)
plotting.group_erd(df)
plotting.threshold_sweep(sw, config.MUSCLE_THRESHOLD)
print(summary.to_string())
print(sw.drop(columns="subject").groupby("threshold").mean().round(1).to_string())
