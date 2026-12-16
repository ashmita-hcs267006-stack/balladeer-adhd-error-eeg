import numpy as np
import pandas as pd
import pytest

from adhd_errors import config as C
from adhd_errors import events
from adhd_errors.emotiv import emotiv_features
from adhd_errors.gaze import gaze_features


def _tags():
    rows = [
        dict(reacted=True, correct=True, duplicated=False, focus="Target", generalTime=10, reactionTime=0.8),
        dict(reacted=True, correct=True, duplicated=False, focus="non_focusable", generalTime=20, reactionTime=1.0),
        dict(reacted=True, correct=False, duplicated=False, focus="Target", generalTime=30, reactionTime=0.6),
        dict(reacted=True, correct=False, duplicated=True, focus="Target", generalTime=31, reactionTime=0.7),
        dict(reacted=False, correct=True, duplicated=False, focus="Target", generalTime=40, reactionTime=np.nan),
        dict(reacted=False, correct=False, duplicated=False, focus="Target", generalTime=50, reactionTime=np.nan),
    ]
    return pd.DataFrame(rows)


def test_event_classes_follow_the_documented_rules():
    ev = events.classify_events(_tags())
    assert ev["cls"].tolist() == ["hit", "gaze_off", "commission", "omission"]   # duplicate + unmatched dropped


def test_event_classes_accept_string_booleans():
    t = _tags().astype({"reacted": str, "correct": str, "duplicated": str})
    assert len(events.classify_events(t)) == 4


def test_behaviour_rates_are_shares_of_recorded_events():
    b = events.behaviour_summary(events.classify_events(_tags()))
    assert b["n_events"] == 4
    assert b["commission_rate"] == pytest.approx(0.25)
    assert b["gaze_off_rate"] == pytest.approx(0.5)      # 1 of 2 correct presses
    assert b["rt_mean"] == pytest.approx(0.9)


def test_lock_maps_geometry_and_window_rules():
    step = C.STEP_S
    ft = 0.5 + np.arange(0, 400) * step                  # frame centres
    series = np.tile(np.arange(400, dtype=float), (1, 1, 1))
    series[..., 150:160] = np.nan                         # artefact bins
    maps, taus = events.lock_maps(series, ft, np.array([50.0]))
    assert maps.shape == (1, 1, 1, 33) and taus[0] == -4 and taus[-1] == 4
    centre = maps[0, 0, 0, 16]                            # tau = 0 -> frame centred at t=50
    assert centre == pytest.approx((50.0 - ft[0]) / step)
    w = events.window_means(maps, taus)
    assert w.shape == (1, 1, 1, 3) and not np.isnan(w).any()
    # an event near the end has an incomplete "after" window -> NaN rather than a partial mean
    late = events.lock_maps(series, ft, np.array([ft[-1] - 1.0]))[0]
    assert np.isnan(events.window_means(late, taus)[0, 0, 0, 2])


def test_gaze_entropy_bounds_and_runs():
    rng = np.random.default_rng(0)
    n = 3000
    t = np.arange(n) / 60
    uniform = pd.DataFrame(dict(timeChecked=t, looked_col=rng.integers(1, 41, n), looked_row=rng.integers(1, 15, n)))
    one = pd.DataFrame(dict(timeChecked=t, looked_col=np.full(n, 5), looked_row=np.full(n, 5)))
    fu, fo = gaze_features(uniform), gaze_features(one)
    assert fo["entropy_bits"] == pytest.approx(0.0)
    assert 8.5 < fu["entropy_bits"] <= np.log2(C.GAZE_N_CELLS) + 1e-9
    assert fo["median_fixation_s"] == pytest.approx(n / 60, rel=0.01)   # one long fixation
    assert fo["shifts_per_min"] == 0 and fo["big_jump_frac"] == 0
    assert gaze_features(uniform.iloc[:100]) is None                   # < 200 rows -> invalid


def test_gaze_gap_splits_fixations():
    t = np.r_[np.arange(300) / 60, 20 + np.arange(300) / 60]
    df = pd.DataFrame(dict(timeChecked=t, looked_col=3, looked_row=3))
    f = gaze_features(df)
    assert f["median_fixation_s"] == pytest.approx(300 / 60, rel=0.05)  # two runs of ~5 s
    assert f["coverage"] < 0.5


def test_emotiv_features_shares_sum_to_one():
    rng = np.random.default_rng(0)
    n = 2000
    d = {"EQ.OVERALL": np.r_[np.full(1500, 1.0), np.full(500, 0.1)]}
    for chans in C.EMOTIV_REGIONS.values():
        for ch in chans:
            for tag in C.EMOTIV_BANDS.values():
                d[f"POW.{ch}.{tag}"] = np.exp(rng.normal(1, 0.3, n))
    f = emotiv_features(pd.DataFrame(d))
    shares = [10 ** f[f"frontal_{b}_share_log10"] for b in ("theta", "alpha", "lowbeta", "highbeta")]
    assert sum(shares) == pytest.approx(1.0)
    assert f["frontal_tbr_log10"] == pytest.approx(f["frontal_theta_log10"] - f["frontal_lowbeta_log10"])
