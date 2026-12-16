"""Event-locked EEG and gaze analysis of attentional errors in ADHD (BALLADEER dataset)."""
import warnings

__version__ = "0.1.0"

# NaN marks artefact bins and missing classes throughout; nan-means over all-NaN slices are expected.
for _msg in ("Mean of empty slice", "All-NaN slice encountered", "Degrees of freedom <= 0"):
    warnings.filterwarnings("ignore", message=_msg, category=RuntimeWarning)
