"""Emotiv EPOC band-power features for Attention Robots (guide section 5.7).

Uses the headset's own 8 Hz band power (columns ``POW.<channel>.<band>``); the
raw 128 Hz EEG is not re-analysed. Whole-session values only: the files carry no
event markers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

PM_COLUMNS = {
    "engagement": "PM.Engagement.Scaled",
    "excitement": "PM.Excitement.Scaled",
    "stress": "PM.Stress.Scaled",
    "relaxation": "PM.Relaxation.Scaled",
}


def _qc(df: pd.DataFrame, quality_col="EQ.OVERALL") -> pd.DataFrame:
    """Keep rows with equipment quality >= half the session maximum (if > 500 rows remain)."""
    if quality_col not in df:
        return df
    q = pd.to_numeric(df[quality_col], errors="coerce")
    keep = df[q >= C.EMOTIV_QUALITY_FRACTION * q.max()]
    return keep if len(keep) > C.EMOTIV_MIN_ROWS_AFTER_QC else df


def emotiv_features(df: pd.DataFrame) -> dict:
    """Region-level median log10 band power, relative shares, TBR and vendor metrics."""
    df = _qc(df)
    logp = {}                                   # (region, band) -> log10 power
    for region, chans in C.EMOTIV_REGIONS.items():
        for band, tag in C.EMOTIV_BANDS.items():
            vals = []
            for ch in chans:
                col = f"POW.{ch}.{tag}"
                if col in df:
                    x = pd.to_numeric(df[col], errors="coerce")
                    x = x[x > 0]
                    if len(x):
                        vals.append(np.median(np.log10(x)))
            logp[(region, band)] = np.mean(vals) if vals else np.nan

    out = {}
    four = ["theta", "alpha", "lowbeta", "highbeta"]
    for region in C.EMOTIV_REGIONS:
        total = np.log10(sum(10 ** logp[(region, b)] for b in four))
        for band in C.EMOTIV_BANDS:
            out[f"{region}_{band}_log10"] = logp[(region, band)]
        for band in four:
            out[f"{region}_{band}_share_log10"] = logp[(region, band)] - total
        out[f"{region}_tbr_log10"] = logp[(region, "theta")] - logp[(region, "lowbeta")]
        out[f"{region}_theta_alpha_log10"] = logp[(region, "theta")] - logp[(region, "alpha")]
    for name, col in PM_COLUMNS.items():
        if col in df:
            out[name] = pd.to_numeric(df[col], errors="coerce").mean()
    return out
