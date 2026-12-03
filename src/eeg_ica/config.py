"""Central settings for the project.

Every number that affects the results lives here, so a reader can see all
the choices in one place and change them without hunting through the code.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"          # raw EDF files are downloaded here
FIGURES_DIR = PROJECT_ROOT / "figures"    # all PNG figures
RESULTS_DIR = PROJECT_ROOT / "results"    # CSV / JSON numbers

# ----------------------------------------------------------------------------
# Dataset: PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)
# 109 volunteers, 64 EEG channels, sampled at 160 Hz, recorded in the USA
# (so mains interference is at 60 Hz).
# ----------------------------------------------------------------------------
SUBJECTS = list(range(1, 11))   # subjects 1..10
# Runs 3, 7 and 11 are "motor execution": the person really opens and closes
# the left or right fist when a target appears. Real movement makes real
# muscle activity, which is what we want to remove.
RUNS = [3, 7, 11]
LINE_FREQ = 60.0                # US mains frequency

# ----------------------------------------------------------------------------
# Pre-processing
# ----------------------------------------------------------------------------
L_FREQ = 1.0      # high-pass (Hz). ICA works badly with slow drifts.
H_FREQ = 75.0     # low-pass (Hz). Just under Nyquist (80 Hz) for 160 Hz data.

# ----------------------------------------------------------------------------
# ICA
# ----------------------------------------------------------------------------
N_COMPONENTS = 30         # keep the 30 strongest PCA directions out of 64
ICA_METHOD = "fastica"    # classic algorithm; see docs/02_mathematics.md
RANDOM_STATE = 97         # fixed seed, so every run gives the same answer
MAX_ITER = 1000

# Muscle-component detection (Dharmaprani et al., 2016, as in MNE-Python).
# A component's score combines (1) a flat/rising high-frequency spectrum,
# (2) a scalp map concentrated at the edge of the head, (3) a "patchy",
# non-smooth scalp map. Scores range roughly from 0 to 1.
MUSCLE_THRESHOLD = 0.5
MUSCLE_L_FREQ = 7.0
MUSCLE_H_FREQ = 45.0

# ----------------------------------------------------------------------------
# Frequency bands used to judge the result
# ----------------------------------------------------------------------------
BANDS = {
    "theta (4-8 Hz)": (4.0, 8.0),
    "alpha/mu (8-13 Hz)": (8.0, 13.0),
    "beta (13-30 Hz)": (13.0, 30.0),
    "gamma/EMG (30-55 Hz)": (30.0, 55.0),
}
BRAIN_BAND = (8.0, 13.0)     # mu rhythm: the motor-cortex brain signal
MUSCLE_BAND = (30.0, 55.0)   # where muscle (EMG) power dominates EEG

# Electrodes over the temporal muscles (jaw / temples) vs over motor cortex.
TEMPORAL_CHANNELS = ["T7", "T8", "FT7", "FT8", "TP7", "TP8", "T9", "T10"]
MOTOR_CHANNELS = ["C3", "C4", "C1", "C2", "Cz"]

for _d in (DATA_DIR, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Standard 10-05 electrode positions. MNE 1.13 renamed "standard_1005" to
# "colin27_1005" (same positions); fall back for older MNE versions.
try:
    import mne as _mne
    MONTAGE = "colin27_1005" if "colin27_1005" in _mne.channels.get_builtin_montages() else "standard_1005"
except Exception:  # pragma: no cover
    MONTAGE = "standard_1005"
