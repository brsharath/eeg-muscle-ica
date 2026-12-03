"""Figures. Every function saves one PNG into figures/ and returns its path.

Colour roles are fixed across all figures so a reader learns them once:
    BEFORE  (orange)  the recording as it came in, muscle included
    AFTER   (blue)    the recording after ICA cleaning
    TRUTH   (aqua)    the known answer, where we have one
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config  # noqa: E402

BEFORE = "#f47230"
AFTER = "#257de0"
TRUTH = "#00b894"
EXTRA = "#6a4ce2"
GREY = "#9c9c9c"
TEXT = "#191919"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": TEXT, "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "lines.linewidth": 1.2, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def _save(fig, name):
    path = config.FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 1. Toy cocktail-party demo
# ---------------------------------------------------------------------------
def toy_demo(t, S, X, S_hat, P, name="01_toy_cocktail_party.png"):
    """Sources | mixtures | recovered, and the matrix W A."""
    n = S.shape[0]
    labels = ["10 Hz rhythm ('brain')", "square wave", "bursts of 30-80 Hz noise ('muscle')"]
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(n, 4, width_ratios=[1, 1, 1, 0.8], wspace=0.25, hspace=0.35)
    win = t < 3.0   # show 3 seconds so the 10 Hz wave is visible
    cols = [("1. Hidden sources  S", S, TRUTH), ("2. Recordings  X = A S", X, BEFORE),
            ("3. ICA output  Ŝ = W X", S_hat, AFTER)]
    for c, (title, M, colr) in enumerate(cols):
        for r in range(n):
            ax = fig.add_subplot(gs[r, c])
            ax.plot(t[win], M[r, win], color=colr, lw=0.8)
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, loc="left")
            if c == 0:
                ax.set_ylabel(labels[r].replace(" (", "\n("), rotation=0, ha="right",
                              va="center", fontsize=8)
            else:
                ax.set_ylabel(["channel 1", "channel 2", "channel 3"][r] if c == 1
                              else f"component {r}", fontsize=8)
            if r < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)")
    ax = fig.add_subplot(gs[:, 3])
    im = ax.imshow(np.abs(P), cmap="Blues", vmin=0)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{P[i, j]:+.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(P[i, j]) > 0.5 * np.abs(P).max() else TEXT)
    ax.set_title("4. W A\n(≈ identity, up to order and scale)", loc="left")
    ax.set_xticks(range(n)), ax.set_yticks(range(n)), ax.grid(False)
    ax.set_xlabel("true source"), ax.set_ylabel("estimated component")
    return _save(fig, name)


# ---------------------------------------------------------------------------
# 2. Semi-synthetic validation
# ---------------------------------------------------------------------------
def semisynthetic_trace(times, clean, dirty, cleaned, ch_name, name="02_semisynthetic_trace.png"):
    fig, axes = plt.subplots(4, 1, figsize=(12, 7.5), sharex=True, sharey=True)
    scale = 1e6
    for ax, y, c, lab in zip(
        axes, [clean, dirty, cleaned, cleaned - clean], [TRUTH, BEFORE, AFTER, GREY],
        ["Known clean EEG (the answer)", "After adding simulated muscle bursts (input)",
         "After ICA cleaning (output)", "Error left over (output minus answer)"]):
        ax.plot(times, y * scale, color=c, lw=0.7)
        ax.set_title(f"{lab}  -  channel {ch_name}", loc="left")
        ax.set_ylabel("µV")
    axes[-1].set_xlabel("time (s)")
    return _save(fig, name)


def semisynthetic_summary(df, name="02_semisynthetic_summary.png"):
    """Error vs the known answer, at each muscle strength (SNR)."""
    g = df.groupby("snr_db")
    snrs = sorted(df["snr_db"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    x = np.arange(len(snrs))
    w = 0.26
    for k, (col, c, lab) in enumerate([
        ("rrmse_dirty", BEFORE, "no cleaning"),
        ("rrmse_auto", AFTER, "ICA, automatic muscle detection"),
        ("rrmse_oracle", EXTRA, "ICA, best possible component choice")]):
        m, s = g[col].mean().values, g[col].std().values
        ax.bar(x + (k - 1) * w, m, w * 0.92, color=c, label=lab, yerr=s,
               error_kw=dict(ecolor=GREY, lw=1))
    ax.set_xticks(x, [f"{s:+.0f} dB" for s in snrs])
    ax.set_xlabel("muscle power relative to EEG on worst electrodes")
    ax.set_ylabel("relative error vs. known clean EEG")
    ax.set_title("A. Distance from the right answer (lower is better)", loc="left")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    m, s = g["artefact_corr"].mean().values, g["artefact_corr"].std().values
    ax.errorbar(snrs, m, yerr=s, color=AFTER, marker="o", ms=7, capsize=3,
                label="removed part vs. true muscle")
    m2, s2 = g["brain_kept_corr"].mean().values, g["brain_kept_corr"].std().values
    ax.errorbar(snrs, m2, yerr=s2, color=TRUTH, marker="s", ms=7, capsize=3,
                label="cleaned EEG vs. true clean EEG")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(snrs, [f"{s:+.0f} dB" for s in snrs])
    ax.set_xlabel("muscle power relative to EEG (dB)")
    ax.set_ylabel("correlation")
    ax.set_title("B. What was removed, and what was kept", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# 3. Real EEG, one subject in detail
# ---------------------------------------------------------------------------
def muscle_scores(scores, idx, threshold, subject, name):
    fig, ax = plt.subplots(figsize=(11, 3.2))
    cols = [BEFORE if i in idx else GREY for i in range(len(scores))]
    ax.bar(range(len(scores)), scores, color=cols, width=0.8)
    ax.axhline(threshold**3, color=TEXT, lw=1, ls="--")
    ax.text(-0.5, threshold**3, f" cut-off {threshold}³ = {threshold**3:.3f}",
            va="bottom", ha="left", fontsize=8)
    ax.set_xticks(range(len(scores)))
    ax.set_xlabel("ICA component")
    ax.set_ylabel("muscle score (0-1)")
    ax.set_title(f"Subject {subject}: {len(idx)} of {len(scores)} components flagged as muscle "
                 "(orange)", loc="left")
    return _save(fig, name)


def ica_component_maps(ica, idx, subject, name, n_show=30):
    """Scalp maps of the components (columns of the estimated mixing matrix)."""
    import mne

    picks = list(range(min(n_show, ica.n_components_)))
    figs = ica.plot_components(picks=picks, show=False, ncols=6, title="")
    fig = figs if not isinstance(figs, list) else figs[0]
    for ax, p in zip([a for a in fig.axes if a.get_title()], picks):
        flagged = p in idx
        ax.set_title(f"IC{p:02d}" + ("  MUSCLE" if flagged else ""),
                     color=BEFORE if flagged else TEXT, fontsize=9,
                     fontweight="bold" if flagged else "normal")
    fig.suptitle(f"Subject {subject}: scalp maps of all {len(picks)} ICA components "
                 f"(columns of the estimated mixing matrix Â); {len(idx)} flagged as muscle",
                 fontsize=11)
    del mne
    return _save(fig, name)


def psd_before_after(freqs, psd_b, psd_a, title, name):
    """Average power spectrum, log scale, before vs after."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.semilogy(freqs, psd_b * 1e12, color=BEFORE, lw=2, label="before cleaning")
    ax.semilogy(freqs, psd_a * 1e12, color=AFTER, lw=2, label="after cleaning")
    for lo, hi, lab in [(8, 13, "mu (brain)"), (30, 55, "muscle band")]:
        ax.axvspan(lo, hi, color=GREY, alpha=0.12, lw=0)
        ax.text((lo + hi) / 2, ax.get_ylim()[1], lab, ha="center", va="top", fontsize=8,
                color="#666666")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (µV²/Hz, log scale)")
    ax.set_title(title, loc="left")
    ax.legend(loc="lower left")
    return _save(fig, name)


def trace_before_after(times, before, after, ch_names, title, name):
    n = len(ch_names)
    fig, ax = plt.subplots(figsize=(12, 0.9 * n + 1.2))
    off = np.max(np.abs(before)) * 1e6 * 1.1
    for i in range(n):
        ax.plot(times, before[i] * 1e6 + i * off, color=BEFORE, lw=0.7,
                label="before" if i == 0 else None)
        ax.plot(times, after[i] * 1e6 + i * off, color=AFTER, lw=0.7,
                label="after" if i == 0 else None)
    ax.set_yticks(np.arange(n) * off, ch_names)
    ax.text(1.0, -0.06, f"vertical spacing between channels = {off:.0f} µV",
            transform=ax.transAxes, ha="right", fontsize=8, color="#666666")
    ax.set_xlabel("time (s)")
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right", ncol=2)
    ax.grid(False)
    return _save(fig, name)


def topomap_band_change(info, pow_b, pow_a, band_name, subject, name):
    import mne

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    vmax = np.log10(max(pow_b.max(), pow_a.max()) * 1e12)
    vmin = np.log10(min(pow_b.min(), pow_a.min()) * 1e12)
    for ax, p, t in [(axes[0], pow_b, "before"), (axes[1], pow_a, "after")]:
        im, _ = mne.viz.plot_topomap(np.log10(p * 1e12), info, axes=ax, show=False,
                                     cmap="Oranges", vlim=(vmin, vmax), contours=0)
        ax.set_title(f"{band_name} power, {t}")
    fig.colorbar(im, ax=axes[:2], shrink=0.7, label="log10 µV²/Hz")
    change = 100 * (pow_a - pow_b) / pow_b
    lim = np.max(np.abs(change))
    im2, _ = mne.viz.plot_topomap(change, info, axes=axes[2], show=False, cmap="RdBu_r",
                                  vlim=(-lim, lim), contours=0)
    axes[2].set_title("% change")
    fig.colorbar(im2, ax=axes[2], shrink=0.7, label="%")
    fig.suptitle(f"Subject {subject}: where the cleaning acted", fontsize=11)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# 4. Real EEG, all subjects
# ---------------------------------------------------------------------------
def group_band_changes(df, name="04_group_band_changes.png"):
    """Per-subject % power change: muscle band at temporal sites vs mu at motor sites."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    subj = df["subject"].values
    x = np.arange(len(subj))
    w = 0.38
    a = df["gamma/EMG (30-55 Hz) | temporal"].values
    b = df["alpha/mu (8-13 Hz) | motor"].values
    ax.bar(x - w / 2, a, w * 0.92, color=BEFORE, label="30-55 Hz power at temporal electrodes")
    ax.bar(x + w / 2, b, w * 0.92, color=AFTER, label="8-13 Hz (mu) power at motor electrodes")
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.set_xticks(x, [f"S{s}" for s in subj])
    ax.set_ylabel("% change after cleaning")
    n_drop = int((a < -50).sum())
    ax.set_title(f"In {n_drop} of {len(a)} subjects 30-55 Hz power at the temples falls by more "
                 "than half; mu power over motor cortex changes much less", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, name)


def group_erd(df, name="04_group_erd.png"):
    """ERD before vs after: points on the diagonal = brain response preserved."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, hand, ch in [(axes[0], "right", "C3"), (axes[1], "left", "C4")]:
        b = df[f"before ERD {hand} hand @ {ch} (%)"]
        a = df[f"after ERD {hand} hand @ {ch} (%)"]
        lo, hi = min(b.min(), a.min()) - 5, max(b.max(), a.max(), 0) + 5
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, ls="--", label="unchanged (y = x)")
        ax.scatter(b, a, s=55, color=AFTER, edgecolor="white", lw=1.5, zorder=3,
                   label="one subject")
        for s, xb, ya in zip(df["subject"], b, a):
            ax.annotate(f"S{s}", (xb, ya), xytext=(4, 3), textcoords="offset points",
                        fontsize=7, color="#666666")
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        ax.set_xlabel("mu ERD before cleaning (%)")
        ax.set_ylabel("mu ERD after cleaning (%)")
        ax.set_title(f"{hand.capitalize()}-hand movement, electrode {ch}", loc="left")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("The brain's own movement response (mu desynchronisation) survives cleaning",
                 fontsize=11)
    return _save(fig, name)


def threshold_sweep(df, chosen, name="05_threshold_sweep.png"):
    g = df.groupby("threshold").mean(numeric_only=True)
    th = g.index.values
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot(th, g["n_removed"], color=EXTRA, marker="o", ms=6)
    ax.set_xlabel("muscle-score threshold")
    ax.set_ylabel("components removed (of 30)")
    ax.set_title("A. Stricter threshold → fewer components removed", loc="left")
    ax.axvline(chosen, color=GREY, ls="--", lw=1)
    ax = axes[1]
    ax.plot(th, g["gamma_temporal"], color=BEFORE, marker="o", ms=6,
            label="30-55 Hz power, temporal electrodes")
    ax.plot(th, g["mu_motor"], color=AFTER, marker="s", ms=6,
            label="8-13 Hz power, motor electrodes")
    ax.axhline(0, color=TEXT, lw=0.8)
    ax.axvline(chosen, color=GREY, ls="--", lw=1)
    ax.text(chosen - 0.01, -30, "value used\n(MNE default)", fontsize=8, color="#666666", ha="right")
    ax.set_xlabel("muscle-score threshold")
    ax.set_ylabel("% power change (mean of subjects)")
    ax.set_title("B. The trade-off: muscle removed vs. brain kept", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, name)
