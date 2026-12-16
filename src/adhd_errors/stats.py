"""Statistics used in the report: Hedges' g, HC3 OLS, BH-FDR, cluster permutation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def hedges_g(a, b) -> float:
    """Small-sample corrected standardised mean difference, a minus b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return np.nan
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (n1 + n2) - 9))


def ols_hc3(y, X):
    """OLS with HC3 heteroskedasticity-consistent errors (t reference distribution).

    Returns (beta, se, t, p) arrays over the columns of X.
    """
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = X.T @ (X * (resid / (1 - h))[:, None] ** 2)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    return beta, se, t, p


def group_effect(y, group, age=None):
    """Age-adjusted group coefficient (ADHD=1, NT=0) with HC3 p-value."""
    y, group = np.asarray(y, float), np.asarray(group, float)
    cols = [np.ones_like(group), group]
    if age is not None:
        cols.append(np.asarray(age, float))
    X = np.column_stack(cols)
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    if ok.sum() < X.shape[1] + 2:
        return np.nan, np.nan
    beta, _, _, p = ols_hc3(y[ok], X[ok])
    return beta[1], p[1]


def bh_fdr(p) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p-values stay NaN."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def pooled_t(x):
    """One-sample t-test against zero, ignoring NaN. Returns (mean, t, p, n)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan, len(x)
    t, p = stats.ttest_1samp(x, 0.0)
    return x.mean(), t, p, len(x)


def contrast_table(diff, group, age, regions, measures=C.MEASURES, windows=tuple(C.WINDOWS)):
    """Pooled and group tests for every region x measure x window cell.

    ``diff`` has shape (participants, regions, measures, windows): each
    participant's (error - hit) difference score, NaN if either class is
    missing. ``group`` is 1 for ADHD and 0 for NT. FDR is applied within this
    call, separately for the pooled and group p-values, as in the report.
    """
    group, age = np.asarray(group), np.asarray(age, float)
    rows = []
    for ri, reg in enumerate(regions):
        for mi, mea in enumerate(measures):
            for wi, win in enumerate(windows):
                y = diff[:, ri, mi, wi]
                mean, t, p_pool, n = pooled_t(y)
                a, b = y[group == 1], y[group == 0]
                _, p_grp = group_effect(y, group, age)
                rows.append(dict(
                    region=reg, measure=mea, window=win, n=n,
                    n_adhd=int((~np.isnan(a)).sum()), n_nt=int((~np.isnan(b)).sum()),
                    pooled_mean_db=mean, pooled_t=t, pooled_p=p_pool,
                    mean_adhd=np.nanmean(a) if (~np.isnan(a)).any() else np.nan,
                    mean_nt=np.nanmean(b) if (~np.isnan(b)).any() else np.nan,
                    hedges_g=hedges_g(a, b), group_p=p_grp,
                ))
    df = pd.DataFrame(rows)
    df["pooled_q"] = bh_fdr(df["pooled_p"])
    df["group_q"] = bh_fdr(df["group_p"])
    return df


def group_test_table(df: pd.DataFrame, measures, group_col="group", age_col="age"):
    """Mann-Whitney, Hedges' g and age-adjusted HC3 for scalar measures; BH across measures."""
    g = (df[group_col] == "ADHD").astype(int).to_numpy()
    rows = []
    for m in measures:
        y = df[m].to_numpy(float)
        a, b = y[g == 1], y[g == 0]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        p_mw = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 1 and len(b) > 1 else np.nan
        _, p_adj = group_effect(y, g, df[age_col].to_numpy(float))
        rows.append(dict(measure=m, n_adhd=len(a), n_nt=len(b), mean_adhd=a.mean() if len(a) else np.nan,
                         mean_nt=b.mean() if len(b) else np.nan, hedges_g=hedges_g(a, b),
                         p_mannwhitney=p_mw, p_age_adjusted=p_adj))
    out = pd.DataFrame(rows)
    out["q_age_adjusted"] = bh_fdr(out["p_age_adjusted"])
    return out


def spearman_table(df: pd.DataFrame, features, outcomes):
    rows = []
    for f in features:
        for o in outcomes:
            sub = df[[f, o]].dropna()
            if len(sub) < 5:
                continue
            rho, p = stats.spearmanr(sub[f], sub[o])
            rows.append(dict(feature=f, outcome=o, n=len(sub), rho=rho, p=p))
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = bh_fdr(out["p"])
    return out


# ----------------------------------------------------------------------------
# Cluster-based permutation test (Maris & Oostenveld, 2007)
# ----------------------------------------------------------------------------
def _clusters(tvals, thresh):
    """Contiguous runs where |t| > thresh with the same sign: (start, end, mass)."""
    out, start = [], None
    tvals = np.nan_to_num(np.asarray(tvals, float))
    sign = np.sign(tvals) * (np.abs(tvals) > thresh)
    for i in range(len(tvals) + 1):
        s = sign[i] if i < len(tvals) else 0
        if start is not None and (s != sign[start]):
            out.append((start, i, float(np.abs(tvals[start:i]).sum())))
            start = None
        if start is None and s != 0:
            start = i
    return out


def _welch_t(a, b):
    na, nb = len(a), len(b)
    se = np.sqrt(a.var(0, ddof=1) / na + b.var(0, ddof=1) / nb)
    return (a.mean(0) - b.mean(0)) / se


def _one_sample_t(x):
    return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))


def cluster_permutation_test(X, groups=None, n_perm=C.N_PERM, thresh=C.CLUSTER_T, seed=0):
    """Cluster-mass permutation test on waveforms ``X`` (participants, time).

    * ``groups`` given (bool array, True = ADHD): Welch t at every time point,
      null by shuffling group labels.
    * ``groups`` None: one-sample t against zero, null by randomly flipping the
      sign of each participant's waveform.

    Returns a list of dicts (start, end, mass, p), one per observed cluster; p is
    the share of permutations whose largest cluster is at least as large.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    ok = ~np.isnan(X).any(axis=1)
    X = X[ok]
    if groups is not None:
        groups = np.asarray(groups, bool)[ok]
        if groups.sum() < 2 or (~groups).sum() < 2:
            return []
    elif len(X) < 3:
        return []

    if groups is None:
        stat = _one_sample_t
        def draw():
            return stat(X * rng.choice([-1.0, 1.0], size=(len(X), 1)))
        obs = stat(X)
    else:
        g = groups
        def draw():
            perm = rng.permutation(g)
            return _welch_t(X[perm], X[~perm])
        obs = _welch_t(X[g], X[~g])

    null = np.zeros(n_perm)
    for i in range(n_perm):
        cl = _clusters(draw(), thresh)
        null[i] = max((m for _, _, m in cl), default=0.0)
    return [dict(start=s, end=e, mass=m, p=(1 + (null >= m).sum()) / (1 + n_perm))
            for s, e, m in _clusters(obs, thresh)]
