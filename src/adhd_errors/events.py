"""Slackline event classes, behaviour measures and EEG-clock alignment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

CLASSES = ("hit", "gaze_off", "commission", "omission")


def _truthy(s: pd.Series) -> pd.Series:
    return s.map(lambda v: str(v).strip().lower() in ("true", "1", "yes"))


def classify_events(tags: pd.DataFrame) -> pd.DataFrame:
    """Assign each tag row to hit / gaze_off / commission / omission.

    Required columns (decoded from the TAGS JSON value): ``reacted``,
    ``correct``, ``duplicated``, ``generalTime``, ``focus``; optional
    ``reactionTime``. Rules (report section III-B):

    * hit        pressed, correct flag, ``focus`` == Target
    * gaze_off   pressed, correct flag, ``focus`` == non_focusable
    * commission pressed, flag not correct, duplicate presses removed
    * omission   not pressed, flag correct

    Rows that match no rule get ``cls`` = None and are dropped.
    """
    ev = tags.copy()
    reacted, correct = _truthy(ev["reacted"]), _truthy(ev["correct"])
    dup = _truthy(ev["duplicated"]) if "duplicated" in ev else pd.Series(False, index=ev.index)
    focus = ev["focus"].astype(str).str.lower() if "focus" in ev else pd.Series("", index=ev.index)

    cls = pd.Series([None] * len(ev), index=ev.index, dtype=object)
    cls[reacted & correct & (focus == "target")] = "hit"
    cls[reacted & correct & (focus == "non_focusable")] = "gaze_off"
    cls[reacted & ~correct & ~dup] = "commission"
    cls[~reacted & correct] = "omission"
    ev["cls"] = cls
    ev["t_game"] = pd.to_numeric(ev["generalTime"], errors="coerce")
    ev["rt"] = pd.to_numeric(ev.get("reactionTime", np.nan), errors="coerce")
    return ev.dropna(subset=["cls", "t_game"]).reset_index(drop=True)


def behaviour_summary(ev: pd.DataFrame) -> dict:
    """Per-participant behaviour measures (guide section 5.5).

    Rates are shares of *recorded* events: correct rejections are not logged,
    so true error rates cannot be computed.
    """
    n = len(ev)
    counts = ev["cls"].value_counts()
    n_hit, n_off = counts.get("hit", 0), counts.get("gaze_off", 0)
    correct_press = ev[ev["cls"].isin(["hit", "gaze_off"]) & ev["rt"].between(0, 5)]
    rt = correct_press["rt"]
    return {
        "n_events": n,
        **{f"n_{c}": int(counts.get(c, 0)) for c in CLASSES},
        "commission_rate": counts.get("commission", 0) / n if n else np.nan,
        "omission_rate": counts.get("omission", 0) / n if n else np.nan,
        "gaze_off_rate": n_off / (n_hit + n_off) if (n_hit + n_off) else np.nan,
        "rt_mean": rt.mean() if len(rt) else np.nan,
        "rt_cv": rt.std(ddof=1) / rt.mean() if len(rt) > 1 else np.nan,
    }


def lock_maps(series, frame_times, event_times, pre=C.MAP_PRE, post=C.MAP_POST, step=C.STEP_S):
    """Cut (regions, bands, time) series around each event.

    Returns (maps, taus) where maps has shape (events, regions, bands, 33) and is
    NaN wherever the bin is outside the recording or inside an artefact frame.
    """
    taus = np.arange(-pre, post + 1e-9, step)
    idx = np.round((np.asarray(event_times)[:, None] + taus[None, :] - frame_times[0]) / step).astype(int)
    ok = (idx >= 0) & (idx < series.shape[-1])
    idx = np.clip(idx, 0, series.shape[-1] - 1)
    maps = np.moveaxis(series[..., idx], -2, 0)            # (events, R, B, taus)
    maps = np.where(ok[:, None, None, :], maps, np.nan)
    return maps, taus


def window_means(maps, taus, windows=None, min_bins=C.MIN_BINS):
    """Average maps inside the before/around/after windows (>= 3 valid bins)."""
    windows = windows or C.WINDOWS
    out = []
    for lo, hi in windows.values():
        m = (taus >= lo) & (taus < hi)
        seg = maps[..., m]
        valid = (~np.isnan(seg)).sum(-1)
        with np.errstate(all="ignore"):
            mean = np.nanmean(seg, axis=-1)
        out.append(np.where(valid >= min_bins, mean, np.nan))
    return np.stack(out, axis=-1)                           # (events, R, B, W)


def choose_offset(sessions, hit_times, regions, bands, offsets=C.OFFSET_GRID):
    """Estimate the EEG-minus-game clock offset from correct presses (section 5.2).

    For every candidate shift, central 13-30 Hz power is averaged around the
    shifted press times, pooled over participants. A press is surrounded by
    sensorimotor beta desynchronisation, so the right shift is the one for
    which the trough is centred on t = 0. The score is the mean power within
    +/-0.5 s minus the mean power in the flanks (0.5-1.5 s either side); the
    shift with the lowest score wins.

    ``sessions`` is a list of objects with ``series`` and ``frame_times``;
    ``hit_times`` the matching list of game-clock hit times.
    """
    r = regions.index(C.ALIGN_REGION)
    b = bands.index(C.ALIGN_BAND[0])
    curves, scores = {}, {}
    for s in offsets:
        stack = []
        for sess, ht in zip(sessions, hit_times):
            if len(ht) == 0:
                continue
            maps, taus = lock_maps(sess.series[r : r + 1, b : b + 1], sess.frame_times, np.asarray(ht) + s)
            stack.append(maps[:, 0, 0, :])
        allm = np.concatenate(stack, axis=0)
        with np.errstate(all="ignore"):
            curve = np.nanmean(allm, axis=0)
        curves[float(s)] = curve
        centre = np.abs(taus) <= 0.5
        flank = (np.abs(taus) > 0.5) & (np.abs(taus) <= 1.5)
        scores[float(s)] = np.nanmean(curve[centre]) - np.nanmean(curve[flank])
    best = min(scores, key=scores.get)
    return best, {"taus": taus, "curves": curves, "scores": scores}
