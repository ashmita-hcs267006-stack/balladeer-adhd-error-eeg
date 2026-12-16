"""End-to-end test on the synthetic cohort: the pipeline must recover the planted ground truth."""
import numpy as np
import pytest

from adhd_errors import pipeline
from adhd_errors.synthetic import make_cohort


@pytest.fixture(scope="module")
def run_offset0():
    parts = make_cohort(n_per_group=6, seed=11, true_offset=0.0, duration=240.0)
    runs = pipeline.process_participants(parts, verbose=False)
    return parts, runs, pipeline.analyse_slackline(parts, runs, verbose=False)


def test_recovers_zero_clock_offset(run_offset0):
    assert abs(run_offset0[2]["offset"]) <= 0.25


def test_recovers_nonzero_clock_offset():
    parts = make_cohort(n_per_group=6, seed=12, true_offset=0.75, duration=240.0)
    runs = pipeline.process_participants(parts, verbose=False)
    res = pipeline.analyse_slackline(parts, runs, verbose=False)
    assert abs(res["offset"] - 0.75) <= 0.25


def test_shared_pre_commission_alpha_drop_is_found(run_offset0):
    t = run_offset0[2]["tables"]
    cell = t[(t.contrast == "commission-hit") & (t.region == "central") & (t.measure == "alpha") & (t.window == "before")]
    assert cell["pooled_mean_db"].iloc[0] < 0
    assert cell["pooled_p"].iloc[0] < 0.05


def test_no_planted_group_effect_survives_fdr(run_offset0):
    t = run_offset0[2]["tables"]
    assert (t["group_p"] < 0.05).mean() < 0.15    # nominal rate is 5%; with n=6 per group allow slack
    assert (t["group_q"] < 0.05).sum() <= 3
    assert len(t) == 3 * 108                      # 6 regions x 6 measures x 3 windows x 3 contrasts


def test_behaviour_table(run_offset0):
    b = run_offset0[2]["behaviour"]
    assert len(b) == 12 and b["commission_rate"].between(0, 1).all()


def test_robots_gaze_group_difference_direction():
    parts = make_cohort(n_per_group=8, seed=3)
    rob = pipeline.analyse_robots(parts)
    f = rob["features"]
    assert f.groupby("group")["entropy_bits"].mean()["ADHD"] < f.groupby("group")["entropy_bits"].mean()["NT"]
    assert "group_tests" in rob and "spearman" in rob


def test_erp_difference_shape(run_offset0):
    parts, runs, res = run_offset0
    waves, times = pipeline.erp_difference(runs, res["offset"], "Cz")
    assert waves.shape == (12, len(times)) and times[0] == -1.0 and times[-1] == pytest.approx(2.0)
    assert np.isfinite(waves).any()
