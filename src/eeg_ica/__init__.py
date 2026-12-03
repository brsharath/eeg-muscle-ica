"""Remove muscle artefacts from real EEG with Independent Component Analysis.

Modules
-------
config         every tunable number in one place
fastica_numpy  a from-scratch FastICA, written to be read
synthetic      toy and semi-synthetic signals with a known answer
data           download and load the PhysioNet EEG Motor Movement/Imagery data
pipeline       filter -> ICA -> find muscle components -> remove them
metrics        numbers that say whether the cleaning worked
plotting       the figures
"""

__version__ = "1.0.0"
