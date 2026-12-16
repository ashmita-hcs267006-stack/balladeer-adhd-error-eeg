import numpy as np
import pytest

from adhd_errors import stats


def test_hedges_g_known_value():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = a + 2.0                       # same spread, shifted by 2 -> d = -2/sd
    sd = a.std(ddof=1)
    expected = (-2.0 / sd) * (1 - 3 / (4 * 10 - 9))
    assert stats.hedges_g(a, b) == pytest.approx(expected)


def test_hedges_g_ignores_nan_and_small_samples():
    assert np.isnan(stats.hedges_g([1.0], [2.0, 3.0]))
    assert stats.hedges_g([1, 2, 3, np.nan], [4, 5, 6]) == stats.hedges_g([1, 2, 3], [4, 5, 6])


def test_bh_fdr_matches_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = stats.bh_fdr(p)
    # reference: sorted p = .005,.01,.03,.04 -> raw q = .02,.02,.04,.04
    assert q[3] == pytest.approx(0.02)
    assert q[0] == pytest.approx(0.02)
    assert q[2] == pytest.approx(0.04)
    assert q[1] == pytest.approx(0.04)
    assert np.isnan(q[4])


def test_bh_fdr_monotone_and_bounded():
    p = np.random.default_rng(1).uniform(size=200)
    q = stats.bh_fdr(p)
    assert (q >= p - 1e-12).all() and (q <= 1).all()


def test_ols_hc3_recovers_coefficients_and_matches_statsmodels_formula():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.normal(size=n)
    y = 1.0 + 2.0 * x + rng.normal(scale=0.5, size=n)
    X = np.column_stack([np.ones(n), x])
    beta, se, t, p = stats.ols_hc3(y, X)
    assert beta == pytest.approx([1.0, 2.0], abs=0.3)
    assert p[1] < 1e-6
    # direct HC3 sandwich
    h = np.diag(X @ np.linalg.inv(X.T @ X) @ X.T)
    e = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ (X.T * (e / (1 - h)) ** 2) @ X @ bread
    assert se == pytest.approx(np.sqrt(np.diag(cov)))


def test_group_effect_detects_and_rejects():
    rng = np.random.default_rng(2)
    g = np.r_[np.ones(25), np.zeros(25)]
    age = rng.uniform(7, 18, 50)
    y_eff = 1.5 * g + 0.1 * age + rng.normal(size=50)
    y_null = 0.1 * age + rng.normal(size=50)
    assert stats.group_effect(y_eff, g, age)[1] < 0.01
    assert stats.group_effect(y_null, g, age)[1] > 0.01


def test_cluster_test_finds_real_cluster_and_not_noise():
    rng = np.random.default_rng(3)
    n, T = 24, 80
    X = rng.normal(size=(n, T))
    X[:, 30:45] += 1.2                           # true effect
    hits = stats.cluster_permutation_test(X, None, n_perm=300, seed=1)
    assert min(c["p"] for c in hits) < 0.01
    noise = rng.normal(size=(n, T))
    cl = stats.cluster_permutation_test(noise, None, n_perm=300, seed=1)
    assert all(c["p"] > 0.01 for c in cl)


def test_cluster_group_test_shape():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 60))
    g = np.r_[np.ones(15), np.zeros(15)].astype(bool)
    X[g, 20:35] += 1.5
    cl = stats.cluster_permutation_test(X, g, n_perm=300, seed=2)
    assert min(c["p"] for c in cl) < 0.05


def test_false_positive_rate_is_controlled_by_bh():
    """With pure-noise 'cells' BH should almost never report q < 0.05."""
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(40):
        p = stats.bh_fdr(rng.uniform(size=108))
        hits += (p < 0.05).any()
    assert hits <= 6
