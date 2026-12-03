"""Step 0: download the EEG data (about 90 MB) into data/.

Run:  python scripts/00_download_data.py
"""
from eeg_ica import config, data

if __name__ == "__main__":
    paths = data.download()
    n = sum(len(v) for v in paths.values())
    print(f"{n} EDF files for subjects {config.SUBJECTS}, runs {config.RUNS} in {config.DATA_DIR}")
