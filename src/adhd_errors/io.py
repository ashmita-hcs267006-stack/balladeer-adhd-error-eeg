"""Loaders for the BALLADEER directory layout.

IMPORTANT: the layout follows the data guide and the dataset README, but the exact
column headers inside the CSV files were not available when this module was
written. Columns are therefore detected heuristically and the loaders raise a
clear error when they cannot find what they need. If a loader fails on your copy
of the data, adjust the ``_find`` hints in this file (and see docs/DATA_AND_VALIDITY.md).

Expected layout::

    <root>/users_demographics.json
    <root>/UBxxxx/SlacklineLvl{1,6}/<unix_start>/UBxxxx_EEG_CGX_<date>.csv   + a *TAGS* file
    <root>/UBxxxx/AttentionRobotsDesktop/<unix_start>/  Emotiv, eye-tracking and game-score files
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import Participant


def _find(columns, *needles):
    for c in columns:
        low = str(c).lower()
        if all(n in low for n in needles):
            return c
    raise KeyError(f"no column containing {needles} among {list(columns)[:12]}...")


def load_demographics(root) -> pd.DataFrame:
    """ADHD / NT participants, grouped by the ``diagnosed`` field (not ``group``).

    The ``group`` field in the metadata disagrees with the diagnosis for 26
    people, so it is not used. People with diagnosed == undetermined are dropped.
    """
    raw = json.loads((Path(root) / "users_demographics.json").read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [{"id": k, **v} for k, v in raw.items()]
    df = pd.DataFrame(raw)
    df["pid"] = df["id"] if "id" in df else df[_find(df.columns, "id")]
    diag = df["diagnosed"].astype(str).str.lower()
    df["label"] = np.select([diag == "yes", diag == "no"], ["ADHD", "NT"], default="undetermined")
    return df[df["label"] != "undetermined"].reset_index(drop=True)


def read_cgx(path):
    """CGX CSV -> (channel names, time in seconds, data[ch, n])."""
    from .config import CGX_CHANNELS

    df = pd.read_csv(path)
    t = df[_find(df.columns, "time")].to_numpy(float)
    t = t - t[0]
    if np.median(np.diff(t)) > 0.5:      # milliseconds -> seconds
        t = t / 1000.0
    names = [c for c in CGX_CHANNELS if c in df.columns]
    if len(names) < 20:
        raise KeyError(f"expected the 29 CGX scalp channels, found {len(names)} in {path}")
    return names, t, df[names].to_numpy(float).T


def read_tags(path) -> pd.DataFrame:
    """TAGS file (timestamp ms, label, JSON value) -> one row per event with decoded fields."""
    df = pd.read_csv(path)
    vcol = next(c for c in df.columns if df[c].astype(str).str.contains("{").any())
    return pd.DataFrame([json.loads(v) for v in df[vcol].astype(str)])


def read_gaze(path) -> pd.DataFrame:
    return pd.read_csv(path)[["timeChecked", "looked_col", "looked_row"]]


def build_participants(root, levels=(1, 6), max_per_group=None):
    """Participants that have a complete EEG + TAGS pair for every requested level."""
    root = Path(root)
    demo = load_demographics(root)
    counts = {"ADHD": 0, "NT": 0}
    parts = []
    for _, r in demo.iterrows():
        if max_per_group and counts[r["label"]] >= max_per_group:
            continue
        pdir = root / str(r["pid"])
        runs = []
        for lv in levels:
            eegs = sorted(pdir.glob(f"SlacklineLvl{lv}/*/*EEG_CGX*.csv"))
            tags = sorted(pdir.glob(f"SlacklineLvl{lv}/*/*TAGS*"))
            if len(eegs) == 1 and len(tags) == 1:
                runs.append((lambda f=eegs[0]: read_cgx(f), read_tags(tags[0])))
        if not runs:
            continue
        gaze = sorted(pdir.glob("AttentionRobotsDesktop/*/*ye*rack*"))
        parts.append(Participant(
            pid=str(r["pid"]), group=r["label"], age=float(r["age"]), sex=int(r.get("sex", 0) or 0),
            runs=runs, gaze=read_gaze(gaze[0]) if gaze else None,
        ))
        counts[r["label"]] += 1
    return parts
