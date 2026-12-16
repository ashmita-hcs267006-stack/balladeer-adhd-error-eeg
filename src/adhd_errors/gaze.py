"""Attention Robots gaze features (guide section 5.6).

A gaze row is written only while the eyes are on a robot, so these features
describe where robots were looked at, not free-viewing gaze.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def gaze_features(df: pd.DataFrame, min_rows=C.GAZE_MIN_ROWS, gap=C.GAZE_GAP_S):
    """Return a dict of gaze features, or None if the file has too few rows.

    Expects columns ``timeChecked`` (s), ``looked_col`` (1-40), ``looked_row`` (1-14).
    """
    if len(df) < min_rows:
        return None
    df = df.sort_values("timeChecked")
    t = df["timeChecked"].to_numpy(float)
    col = df["looked_col"].to_numpy(float)
    row = df["looked_row"].to_numpy(float)
    cell = col * 100 + row

    dt = np.diff(t)
    cont = dt <= gap                              # consecutive samples without a gap
    duration = t[-1] - t[0]
    changed = cell[1:] != cell[:-1]

    # fixation = run of consecutive samples on one cell with no gap
    new_run = np.r_[True, ~cont | changed]
    run_id = np.cumsum(new_run) - 1
    period = np.median(dt[cont]) if cont.any() else 1 / 60
    first = pd.Series(t).groupby(run_id).min()
    last = pd.Series(t).groupby(run_id).max()
    fixation = float(np.median(last - first + period))

    _, counts = np.unique(cell, return_counts=True)
    p = counts / counts.sum()
    step = np.hypot(np.diff(col), np.diff(row))[cont]

    return {
        "coverage": float(dt[cont].sum() / duration) if duration > 0 else np.nan,
        "shifts_per_min": float((changed & cont).sum() / (duration / 60)) if duration > 0 else np.nan,
        "median_fixation_s": fixation,
        "n_cells": int(len(counts)),
        "entropy_bits": float(-(p * np.log2(p)).sum()),
        "col_sd": float(col.std(ddof=1)),
        "row_sd": float(row.std(ddof=1)),
        "mean_step": float(step.mean()) if len(step) else np.nan,
        "big_jump_frac": float((step > C.GAZE_BIG_JUMP).mean()) if len(step) else np.nan,
    }
