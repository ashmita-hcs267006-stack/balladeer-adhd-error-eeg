"""End-to-end analysis: participants in, tables out.

The same code path is used for real BALLADEER data (via :mod:`adhd_errors.io`)
and for the synthetic cohort (:mod:`adhd_errors.synthetic`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import config as C
from . import eeg, events, stats
from .emotiv import emotiv_features
from .gaze import gaze_features


@dataclass
class Participant:
    pid: str
    group: str                       # "ADHD" or "NT"
    age: float
    sex: int
    # One entry per Slackline run (level). Each is (load_eeg, tags) where
    # load_eeg() -> (ch_names, t_seconds, x[ch, n] in uV) and tags is the decoded
    # TAGS table (see events.classify_events). The paper pools levels 1 and 6.
    runs: list
    gaze: Optional[pd.DataFrame] = None
    emotiv: Optional[pd.DataFrame] = None
    robots_scores: Optional[dict] = None   # e.g. {"commissions": 5, "omissions": 2}


@dataclass
class SessionFeatures:
    pid: str
    series: np.ndarray               # (regions, bands, frames), dB re session mean
    frame_times: np.ndarray
    regions: list
    bands: list
    erp: dict                        # region -> 250 Hz low-passed waveform
    erp_fs: int
    flagged_fraction: float
    n_bad_channels: int
    events: pd.DataFrame = field(default_factory=pd.DataFrame)


def process_run(pid: str, load_eeg: Callable, tags: pd.DataFrame) -> SessionFeatures:
    """Slackline EEG pipeline for one run (guide section 5.1)."""
    ch_names, t, x = load_eeg()
    _, x = eeg.resample_uniform(t, x)
    x, fs = eeg.preprocess(x)
    bad = eeg.find_bad_channels(x)
    x = eeg.common_average(x, bad)
    power, freqs, frame_times, artefact = eeg.spectrogram(x, fs)
    db = eeg.to_db_relative(power, artefact)
    series, regions, bands = eeg.band_region_series(db, freqs, ch_names, artefact)
    erp = eeg.region_waveforms(eeg.lowpass(x, fs), ch_names)
    return SessionFeatures(
        pid=pid, series=series, frame_times=frame_times, regions=regions, bands=bands,
        erp=erp, erp_fs=fs, flagged_fraction=float(artefact.mean()), n_bad_channels=int(bad.sum()),
        events=events.classify_events(tags),
    )


def process_participants(participants, verbose=True):
    """Returns a list (one per participant) of lists of SessionFeatures (one per run)."""
    out = []
    for i, p in enumerate(participants, 1):
        if verbose:
            print(f"  [{i}/{len(participants)}] {p.pid} ({p.group})")
        out.append([process_run(p.pid, le, tg) for le, tg in p.runs])
    return out


def _with_tbr(w: np.ndarray, bands: list) -> np.ndarray:
    """Window means (events, R, B, W) -> (events, R, 6 measures, W) with TBR appended."""
    idx = [bands.index(b) for b in C.BANDS]
    tbr = w[:, :, bands.index("theta"), :] - w[:, :, bands.index("lowbeta"), :]
    return np.concatenate([w[:, :, idx, :], tbr[:, :, None, :]], axis=2)


def event_features(sess: SessionFeatures, offset: float):
    """Window means per event, shape (events, R, measures, W)."""
    maps, taus = events.lock_maps(sess.series, sess.frame_times, sess.events["t_game"].to_numpy() + offset)
    return _with_tbr(events.window_means(maps, taus), sess.bands)


def difference_scores(runs_by_participant, offset):
    """Per-participant class means and error-minus-hit difference scores.

    Events from all of a participant's runs are pooled before averaging.
    Returns {contrast: array (participants, regions, measures, windows)}.
    """
    out = {k: [] for k in C.CONTRASTS}
    for runs in runs_by_participant:
        w = np.concatenate([event_features(s, offset) for s in runs])
        cls = np.concatenate([s.events["cls"].to_numpy() for s in runs])
        mean = {}
        for c in events.CLASSES:
            sel = cls == c
            with np.errstate(all="ignore"):
                mean[c] = np.nanmean(w[sel], axis=0) if sel.any() else np.full(w.shape[1:], np.nan)
        for name, (num, den) in C.CONTRASTS.items():
            out[name].append(mean[num] - mean[den])
    return {k: np.stack(v) for k, v in out.items()}


def erp_difference(runs_by_participant, offset, region, error_class="commission"):
    """Participant-level (error - hit) ERP waveforms, -1..+2 s at 50 Hz.

    Epochs are baseline-corrected (-1.0 to -0.5 s) and rejected above 60 uV.
    Returns (waves[participants, time], NaN rows when a class is missing; times).
    """
    fs = runs_by_participant[0][0].erp_fs
    lo, hi = C.ERP_WINDOW
    n = int(round((hi - lo) * fs)) + 1
    nb = int(round((C.ERP_BASELINE[1] - C.ERP_BASELINE[0]) * fs))
    dec = fs // C.ERP_FS_OUT
    out_len = len(np.arange(n)[::dec])
    waves = []
    for runs in runs_by_participant:
        ep = {error_class: [], "hit": []}
        for s in runs:
            x = s.erp[region]
            for cname in ep:
                for te in s.events.loc[s.events["cls"] == cname, "t_game"] + offset:
                    i0 = int(round((te + lo) * fs))
                    if i0 < 0 or i0 + n > len(x):
                        continue
                    e = x[i0 : i0 + n]
                    e = e - np.nanmean(e[:nb])
                    if np.nanmax(np.abs(e)) <= C.ERP_REJECT_UV:
                        ep[cname].append(e)
        if ep[error_class] and ep["hit"]:
            waves.append((np.mean(ep[error_class], 0) - np.mean(ep["hit"], 0))[::dec])
        else:
            waves.append(np.full(out_len, np.nan))
    return np.stack(waves), (np.arange(n) / fs + lo)[::dec]


def analyse_slackline(participants, runs_by_participant, offset=None, verbose=True):
    """Clock alignment, behaviour and event-locked statistics for Slackline."""
    flat = [s for runs in runs_by_participant for s in runs]
    regions, bands = flat[0].regions, flat[0].bands
    curves = None
    if offset is None:
        hit_times = [s.events.loc[s.events["cls"] == "hit", "t_game"].to_numpy() for s in flat]
        offset, curves = events.choose_offset(flat, hit_times, regions, bands)
        if verbose:
            print(f"chosen clock offset: {offset:+.2f} s")
    diffs = difference_scores(runs_by_participant, offset)
    group = np.array([p.group == "ADHD" for p in participants], int)
    age = np.array([p.age for p in participants], float)
    tables = [stats.contrast_table(d, group, age, regions).assign(contrast=k) for k, d in diffs.items()]
    behaviour = pd.DataFrame([
        {"pid": p.pid, "group": p.group, "age": p.age,
         **events.behaviour_summary(pd.concat([s.events for s in runs], ignore_index=True))}
        for p, runs in zip(participants, runs_by_participant)
    ])
    return dict(offset=offset, curves=curves, diffs=diffs, tables=pd.concat(tables, ignore_index=True),
                behaviour=behaviour, group=group, age=age, regions=regions)


def analyse_robots(participants):
    """Gaze, game-score and Emotiv group tests plus Spearman links to errors."""
    rows = []
    for p in participants:
        row = {"pid": p.pid, "group": p.group, "age": p.age}
        if p.gaze is not None:
            row.update(gaze_features(p.gaze) or {})
        if p.emotiv is not None:
            row.update(emotiv_features(p.emotiv))
        if p.robots_scores:
            row.update({f"robots_{k}": v for k, v in p.robots_scores.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    gaze_cols = [c for c in ("entropy_bits", "row_sd", "col_sd", "shifts_per_min", "median_fixation_s",
                             "big_jump_frac", "coverage", "n_cells", "mean_step") if c in df]
    emo_cols = [c for c in df if c.endswith("_share_log10") or c.endswith("_tbr_log10")
                or c in ("engagement", "excitement", "stress", "relaxation")]
    score_cols = [c for c in ("robots_commissions", "robots_omissions") if c in df]
    out = {"features": df}
    if score_cols:
        out["group_tests"] = stats.group_test_table(df, score_cols + gaze_cols + emo_cols)
        out["spearman"] = stats.spearman_table(df, gaze_cols + emo_cols, score_cols)
    return out
