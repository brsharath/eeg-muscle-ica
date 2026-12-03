"""Download and load the PhysioNet EEG Motor Movement/Imagery dataset.

Dataset: Schalk et al. (2004), hosted on PhysioNet (Goldberger et al., 2000).
https://physionet.org/content/eegmmidb/1.0.0/

Each subject sat in front of a screen while 64 electrodes recorded EEG at
160 samples per second. In runs 3, 7 and 11 a target appeared on the left or
right of the screen and the subject opened and closed the matching fist.
The annotations mark rest (T0), left fist (T1) and right fist (T2).
"""
from __future__ import annotations

import mne
from mne.datasets import eegbci

from . import config


def download(subjects=None, runs=None) -> dict[int, list[str]]:
    """Download (or find already-downloaded) EDF files. Returns {subject: [paths]}."""
    subjects = subjects or config.SUBJECTS
    runs = runs or config.RUNS
    paths = {}
    for s in subjects:
        files = eegbci.load_data(s, runs, path=str(config.DATA_DIR), update_path=False)
        paths[s] = [str(f) for f in files]
    return paths


def load_subject(subject: int, runs=None) -> mne.io.BaseRaw:
    """Load one subject's runs, joined into one continuous recording.

    Steps:
    * read the EDF files and join them end to end;
    * rename channels from the file's style ("Fc5.") to the standard
      10-10 names ("FC5") so MNE can look up where each electrode sits;
    * attach the standard electrode positions (needed for scalp maps and
      for the muscle detector, which looks at *where* a component is).
    """
    runs = runs or config.RUNS
    files = eegbci.load_data(subject, runs, path=str(config.DATA_DIR), update_path=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose="error") for f in files]
    raw = mne.concatenate_raws(raws, verbose="error")
    eegbci.standardize(raw)
    raw.set_montage(mne.channels.make_standard_montage(config.MONTAGE), verbose="error")
    raw.info["line_freq"] = config.LINE_FREQ
    raw.info["subject_info"] = {"his_id": f"S{subject:03d}"}
    return raw
