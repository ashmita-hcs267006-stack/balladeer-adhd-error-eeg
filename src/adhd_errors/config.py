"""Constants shared across the pipeline.

Every value here is taken from the methods section of the report and the
data guide (see docs/DATA_AND_VALIDITY.md).
"""
from __future__ import annotations

# --- Slackline EEG (CGX, 29 channels) --------------------------------------
FS_RAW = 500            # Hz, after interpolation onto a regular grid
FS_PROC = 250           # Hz, after decimation
BANDPASS = (1.0, 45.0)  # Hz, 4th-order Butterworth, zero phase
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
BAD_SD_HIGH = 3.0       # channel bad if SD > 3 x median SD
BAD_SD_LOW = 0.2        # ... or SD < 0.2 x median SD
WIN_S = 1.0             # spectrogram window (Hann)
STEP_S = 0.25           # spectrogram step
FMIN, FMAX = 1, 40      # Hz kept from the spectrogram
ARTEFACT_UV = 150.0     # a 1-s frame is flagged if any good channel exceeds this

CGX_CHANNELS = [
    "AF7", "Fpz", "F7", "Fz", "T7", "FC6", "Fp1", "F4", "C4", "Oz", "CP6", "Cz", "PO8", "CP5",
    "O2", "O1", "P3", "P4", "P7", "P8", "Pz", "PO7", "T8", "C3", "Fp2", "F3", "F8", "FC5", "AF8",
]

# Band edges in Hz; a bin belongs to a band if lo <= f < hi.
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "lowbeta": (13, 20),
    "highbeta": (20, 30),
}
# Extra band used only for the clock-alignment step (central 13-30 Hz).
ALIGN_BAND = ("beta", (13, 30))
MEASURES = list(BANDS) + ["TBR"]  # TBR = theta - low beta, in dB

REGIONS = {
    "frontal": ["Fz", "F3", "F4"],
    "central": ["Cz", "C3", "C4"],
    "parietal": ["Pz", "P3", "P4"],
    "occipital": ["O1", "O2", "Oz"],
    "temporal": ["T7", "T8", "P7", "P8"],
    # Frontopolar sites mostly pick up eye movements; kept as an ocular marker.
    "frontopolar": ["Fp1", "Fp2", "Fpz", "AF7", "AF8"],
}
OCULAR_REGIONS = ("frontopolar",)
ALIGN_REGION = "central"

# --- Event-locked maps ------------------------------------------------------
MAP_PRE, MAP_POST = 4.0, 4.0      # seconds around each event
WINDOWS = {"before": (-3.0, -1.0), "around": (-1.0, 1.0), "after": (1.0, 3.0)}
MIN_BINS = 3                       # valid 0.25-s bins needed per window
OFFSET_GRID = tuple(i * 0.25 for i in range(-6, 7))  # -1.5 ... +1.5 s
CONTRASTS = {
    "commission-hit": ("commission", "hit"),
    "omission-hit": ("omission", "hit"),
    "hit_unfocused-hit": ("gaze_off", "hit"),
}

# --- ERPs -------------------------------------------------------------------
ERP_REGIONS = {"Fz": ["Fz", "F3", "F4"], "Cz": ["Cz", "C3", "C4"], "Pz": ["Pz", "P3", "P4"]}
ERP_LOWPASS = 20.0
ERP_WINDOW = (-1.0, 2.0)
ERP_BASELINE = (-1.0, -0.5)
ERP_REJECT_UV = 60.0
ERP_FS_OUT = 50
CLUSTER_T = 2.03
N_PERM = 1000

# --- Gaze (Attention Robots) -----------------------------------------------
GAZE_MIN_ROWS = 200
GAZE_GAP_S = 0.1
GAZE_BIG_JUMP = 5.0
GAZE_N_CELLS = 40 * 14  # 560 cells -> max entropy log2(560) = 9.13 bits

# --- Emotiv (Attention Robots) ---------------------------------------------
EMOTIV_REGIONS = {
    "frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"],
    "temporal": ["T7", "T8"],
    "parieto_occipital": ["P7", "P8", "O1", "O2"],
}
# Emotiv band names as they appear in the POW.<channel>.<band> columns.
EMOTIV_BANDS = {
    "theta": "Theta",
    "alpha": "Alpha",
    "lowbeta": "BetaL",
    "highbeta": "BetaH",
    "gamma": "Gamma",
}
EMOTIV_MIN_ROWS_AFTER_QC = 500
EMOTIV_QUALITY_FRACTION = 0.5
