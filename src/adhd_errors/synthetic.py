"""Synthetic stand-in for BALLADEER so the pipeline can be run and tested offline.

The generator injects a *known* ground truth:

* sensorimotor beta desynchronisation around every press, on the EEG clock
  ``game time + true_offset`` (so the alignment step has something to recover);
* a drop in central alpha before commissions, in both groups (a shared effect);
* nothing group-specific in the EEG, so correct group tests should NOT survive FDR;
* ADHD gaze is more concentrated (lower entropy) than NT gaze.

None of the numbers it produces are scientific results.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import config as C
from .pipeline import Participant

CGX_CHANNELS = C.CGX_CHANNELS


def _pink(rng, n, fs):
    white = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    f[0] = f[1]
    x = np.fft.irfft(white / np.sqrt(f), n)
    return x / x.std()


def _band(rng, n, fs, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(n))
    return x / x.std()


def make_events(rng, adhd: bool, duration=300.0, n_events=45):
    """Event table in the format :func:`adhd_errors.events.classify_events` expects."""
    t = np.sort(rng.uniform(8, duration - 8, n_events))
    p = np.array([0.62, 0.12, 0.16, 0.10]) if not adhd else np.array([0.55, 0.20, 0.15, 0.10])
    kind = rng.choice(["hit", "gaze_off", "commission", "omission"], n_events, p=p)
    rows = []
    for ti, k in zip(t, kind):
        rows.append(dict(
            generalTime=ti,
            reacted=k != "omission",
            correct=k != "commission",
            duplicated=False,
            focus="Target" if k in ("hit", "commission") else "non_focusable",
            reactionTime=float(np.clip(rng.normal(0.9, 0.25), 0.2, 3.0)) if k != "omission" else np.nan,
        ))
    return pd.DataFrame(rows)


def make_eeg(rng, ev: pd.DataFrame, true_offset=0.0, duration=300.0, fs=C.FS_RAW):
    """29-channel EEG (uV) with a beta ERD at each press and an alpha dip before commissions."""
    n = int(duration * fs)
    tt = np.arange(n) / fs
    names = CGX_CHANNELS
    central = {"C3", "Cz", "C4"}
    press = ev.loc[ev["reacted"].astype(bool), "generalTime"].to_numpy() + true_offset
    comm = ev.loc[~ev["correct"].astype(bool), "generalTime"].to_numpy() + true_offset

    def dip(centres, width):
        m = np.zeros(n)
        for c in centres:
            m += np.exp(-((tt - c) ** 2) / (2 * width ** 2))
        return m

    beta_mod = np.clip(1 - 0.7 * dip(press, 0.4), 0.15, None)
    alpha_mod = np.clip(1 - 0.5 * dip(comm - 2.0, 0.7), 0.2, None)   # pre-commission, ~ -3 to -1 s
    x = np.empty((len(names), n))
    for i, name in enumerate(names):
        sig = 12 * _pink(rng, n, fs) + 1.5 * np.sin(2 * np.pi * 50 * tt)
        if name in central:
            sig += 6 * _band(rng, n, fs, 13, 30) * beta_mod
            sig += 6 * _band(rng, n, fs, 8, 13) * alpha_mod
        else:
            sig += 2 * _band(rng, n, fs, 13, 30) + 3 * _band(rng, n, fs, 8, 13)
        x[i] = sig
    x[names.index("T8")] *= 0.05   # one flat channel so bad-channel rejection is exercised
    return names, tt, x


def make_gaze(rng, adhd: bool, duration=275.0):
    """Gaze rows on a 40 x 14 grid; ADHD gaze is more concentrated."""
    n = int(rng.integers(3000, 6000))
    t = np.sort(rng.uniform(0, duration, n))
    spread = 2.2 if adhd else 3.6
    cx, cy = rng.uniform(15, 25), rng.uniform(5, 9)
    col = np.clip(np.round(rng.normal(cx, spread * 2.2, n)), 1, 40)
    row = np.clip(np.round(rng.normal(cy, spread, n)), 1, 14)
    return pd.DataFrame(dict(timeChecked=t, weight=100, looked_col=col.astype(int), looked_row=row.astype(int)))


def make_emotiv(rng, hf_scale=1.0, seconds=275):
    n = seconds * 8
    d = {"EQ.OVERALL": rng.uniform(0.6, 1.0, n)}
    for chans in C.EMOTIV_REGIONS.values():
        for ch in chans:
            base = {"theta": 8.0, "alpha": 6.0, "lowbeta": 3.0, "highbeta": 1.5 * hf_scale, "gamma": 0.8}
            for band, tag in C.EMOTIV_BANDS.items():
                d[f"POW.{ch}.{tag}"] = base[band] * np.exp(rng.normal(0, 0.4, n))
    d["PM.Engagement.Scaled"] = rng.uniform(0.4, 0.9, n)
    return pd.DataFrame(d)


def make_cohort(n_per_group=8, seed=0, true_offset=0.0, duration=300.0):
    """List of :class:`Participant` objects with known ground truth."""
    rng = np.random.default_rng(seed)
    people = []
    for g in ("ADHD", "NT"):
        for i in range(n_per_group):
            adhd = g == "ADHD"
            ev = make_events(rng, adhd, duration)
            tags = ev.copy()
            eeg_seed = int(rng.integers(1 << 31))
            commissions = int((~ev["correct"].astype(bool)).sum())
            people.append(Participant(
                pid=f"SYN{g}{i:02d}", group=g,
                age=float(np.clip(rng.normal(12.8 if adhd else 13.3, 3), 7, 18)), sex=int(rng.integers(1, 3)),
                runs=[(lambda s=eeg_seed, e=ev: make_eeg(np.random.default_rng(s), e, true_offset, duration), tags)],
                gaze=make_gaze(rng, adhd),
                emotiv=make_emotiv(rng, hf_scale=0.7 if adhd else 1.0),
                robots_scores={"commissions": commissions + int(rng.integers(0, 4)), "omissions": int(rng.integers(0, 10))},
            ))
    return people


def tags_to_json_rows(ev: pd.DataFrame) -> pd.DataFrame:
    """Encode events like a raw TAGS file (timestamp in ms, label, JSON value)."""
    rows = []
    for _, r in ev.iterrows():
        val = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        val = {k: (bool(v) if isinstance(v, (np.bool_,)) else v) for k, v in val.items()}
        rows.append(dict(timestamp=int(r["generalTime"] * 1000), label="event", value=json.dumps(val, default=float)))
    return pd.DataFrame(rows)
