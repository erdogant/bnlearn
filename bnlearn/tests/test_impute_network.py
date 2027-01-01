"""Tests for bn.impute.network."""
import itertools
import logging

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import bnlearn as bn


def _mask(df, fraction, seed):
    return df.mask(np.random.default_rng(seed).random(df.shape) < fraction)


# %% Discrete
def _discrete(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.choice(['x', 'y', 'z'], n, p=[.2, .5, .3])
    b = rng.integers(0, 2, n)
    c = np.where(rng.random(n) < .8, (a == 'x') ^ (b == 1), rng.random(n) < .5)
    d = np.where(rng.random(n) < .7, c.astype(int) + b, rng.integers(0, 3, n))
    df = pd.DataFrame({'a': a, 'b': b, 'c': c, 'd': d})
    model = bn.make_DAG([('a', 'c'), ('b', 'c'), ('c', 'd'), ('b', 'd')])
    return df, bn.parameter_learning.fit(model, df, methodtype='ml')


@pytest.mark.parametrize('max_combinations', [10000, 0])
def test_discrete_equals_variable_elimination(monkeypatch, max_combinations):
    # 0: every value is imputed with bn.inference.fit, the method for many connected missing values
    monkeypatch.setattr(bn.impute, '_MAX_COMBINATIONS', max_combinations)
    df, model = _discrete()
    missing = _mask(df, 0.3, 1).iloc[:60]
    out = bn.impute.network(missing, model)
    assert not out.isna().any(axis=None)
    assert missing.isna().sum().sum() > 50
    for i, j in zip(*np.where(missing.isna())):
        evidence = missing.iloc[i].dropna().to_dict()
        query = bn.inference.fit(model, variables=[df.columns[j]], evidence=evidence, to_df=False)
        state = query.state_names[df.columns[j]].index(out.iloc[i, j])
        assert query.values[state] == pytest.approx(query.values.max(), rel=1e-9)
    # Observed values do not change
    assert (out.where(missing.notna()).astype(object).fillna(-1) == missing.astype(object).fillna(-1)).all(axis=None)


# %% Continuous
def test_linear_gaussian_equals_conditional_mean_of_multivariate_normal():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 2, 500)
    y = 1e4 * x + rng.normal(0, 1e4, 500)
    z = 1e-3 * x - 1e-7 * y + rng.normal(0, 1e-3, 500)
    w = 2 * z + rng.normal(0, 1e-3, 500)
    df = pd.DataFrame({'x': x, 'y': y, 'z': z, 'w': w})
    model = bn.parameter_learning.fit(bn.make_DAG([('x', 'y'), ('x', 'z'), ('y', 'z'), ('z', 'w')]), df)
    names, (_, mu, W) = list(df.columns), bn.inference._gaussian_system(bn.inference._linear_gaussian_nodes(model['model']))
    order = list(bn.inference._linear_gaussian_nodes(model['model']))
    idx = [order.index(v) for v in names]
    mu, cov = mu[idx], (W @ W.T)[np.ix_(idx, idx)]
    missing = _mask(df, 0.4, 1)
    out = bn.impute.network(missing, model).to_numpy()
    for row, res in zip(missing.to_numpy(), out):
        m = np.isnan(row)
        if not m.any(): continue
        sd = np.sqrt(np.diag(cov))
        cor = cov / np.outer(sd, sd)
        gain = cor[np.ix_(m, ~m)] @ np.linalg.inv(cor[np.ix_(~m, ~m)]) if (~m).any() else np.zeros((m.sum(), 0))
        expected = mu[m] + sd[m] * (gain @ ((row - mu) / sd)[~m])
        np.testing.assert_allclose((res[m] - mu[m]) / sd[m], (expected - mu[m]) / sd[m], atol=1e-8)


# %% Mixed
def _mixed(n=3000, seed=0):
    """g -> x, h -> x, x -> y, g -> y, and the discrete node s with the continuous parent y."""
    rng = np.random.default_rng(seed)
    g = rng.choice(['a', 'b'], n, p=[.6, .4])
    h = rng.integers(0, 3, n)
    x = np.where(g == 'a', 0., 2.) + h + rng.normal(0, 1, n)
    y = np.where(g == 'a', 1., -.5) * x + rng.normal(0, .7, n)
    s = np.where(rng.random(n) < 1 / (1 + np.exp(-2 * y)), 'on', 'off')
    df = pd.DataFrame({'g': g, 'h': h, 'x': x, 'y': y, 's': s})
    model = bn.make_DAG([('g', 'x'), ('h', 'x'), ('x', 'y'), ('g', 'y'), ('y', 's')])
    return df, bn.parameter_learning.fit(model, df, methodtype='cg', discrete_method='ml')


def _brute_force(model, row):
    """Posterior of all missing values in a row, by summing over the states and a fine grid for x and y."""
    cont = {c['variable']: c for c in model['continuous_cpds']}
    soft = model['softmax_cpds'][0]
    grid = np.linspace(-12, 14, 1301)
    xs = grid if pd.isna(row['x']) else np.array([row['x']])
    ys = grid if pd.isna(row['y']) else np.array([row['y']])
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    options = [[v] if not pd.isna(v) else states for v, states in ((row['g'], ['a', 'b']), (row['h'], [0, 1, 2]), (row['s'], soft['states']))]
    total, sums = 0, {}
    cfg_s = soft['configs'][()]
    logits = Y[..., None] * cfg_s['coef'][:, 0] + cfg_s['intercept']
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    for g, h, s in itertools.product(*options):
        p = 1
        for name, value in (('g', g), ('h', h)):
            cpd = model['model'].get_cpds(name)
            p = p * cpd.values[list(cpd.state_names[name]).index(value)]
        cx, cy = cont['x'], cont['y']
        fx = cx['configs'][tuple({'g': g, 'h': h}[v] for v in cx['disc_parents'])]
        fy = cy['configs'][(g,)]
        p = p * norm.pdf(X, fx['beta'][0], fx['std']) * norm.pdf(Y, fy['beta'][0] + fy['beta'][1] * X, fy['std']) * probs[..., soft['states'].index(s)]
        total += p.sum()
        for key, value in ((('g', g), p.sum()), (('h', h), p.sum()), (('s', s), p.sum()), ('x', (p * X).sum()), ('y', (p * Y).sum())):
            sums[key] = sums.get(key, 0) + value
    return {k: v / total for k, v in sums.items()}


def test_mixed_equals_numerical_integration():
    df, model = _mixed()
    patterns = [c for r in range(1, 6) for c in itertools.combinations(df.columns, r)]
    missing = df.iloc[:len(patterns) * 2].copy().astype({'h': float})
    for i, pattern in enumerate(patterns * 2):
        missing.loc[i, list(pattern)] = np.nan
    out = bn.impute.network(missing, model, n_samples=20000, seed=0)
    assert not out.isna().any(axis=None)
    for i, pattern in enumerate(patterns * 2):
        expected = _brute_force(model, missing.loc[i])
        for name in pattern:
            if name in ('x', 'y'):
                # Only approximate if y, which has a discrete child, is missing
                tol = 0.05 if 'y' in pattern else 1e-4
                assert out.loc[i, name] == pytest.approx(expected[name], abs=tol), (i, pattern)
            else:
                best = max(v for k, v in expected.items() if k[0] == name)
                assert expected[(name, out.loc[i, name])] >= best - 0.01, (i, pattern)


def test_seed_and_batches(monkeypatch):
    df, model = _mixed()
    missing = _mask(df, 0.3, 2).iloc[:300]
    a = bn.impute.network(missing, model, seed=3)
    pd.testing.assert_frame_equal(a, bn.impute.network(missing, model, seed=3))
    monkeypatch.setattr(bn.impute, '_MAX_BATCH', 5000)
    b = bn.impute.network(missing, model, seed=4)
    assert (a[['x', 'y']] - b[['x', 'y']]).abs().max(axis=None) < 0.3


# %% Input and output
def test_index_types_and_other_columns_are_kept():
    df, model = _discrete()
    missing = df.iloc[:6].copy()
    missing['c'] = missing['c'].astype(object)
    missing.loc[2, 'c'] = None
    missing['a'] = missing['a'].astype('category')
    missing.loc[3, 'a'] = np.nan
    missing['b'] = missing['b'].astype('Int64')
    missing.loc[4, 'b'] = pd.NA
    missing['other'] = [1, np.nan, 3, 4, 5, 6]
    missing.index = [7, 7, 8, 9, 9, 1]  # duplicates
    before = missing.copy()
    out = bn.impute.network(missing[['other', 'd', 'c', 'b', 'a']], model)
    pd.testing.assert_frame_equal(missing, before)
    assert list(out.columns) == ['other', 'd', 'c', 'b', 'a']
    assert list(out.index) == list(missing.index)
    assert (out[['a', 'b']].dtypes == missing[['a', 'b']].dtypes).all()
    assert out['other'].isna().sum() == 1
    assert not out[['a', 'b', 'c', 'd']].isna().any(axis=None)
    assert out['c'].iloc[2] in (True, False)
    # Nothing to impute
    pd.testing.assert_frame_equal(bn.impute.network(df, model), df)


def test_impossible_rows_remain_missing(caplog):
    df = pd.DataFrame({'a': ['x', 'x', 'y', 'y'] * 5, 'b': ['p', 'p', 'q', 'q'] * 5, 'c': ['u', 'v'] * 10})
    model = bn.parameter_learning.fit(bn.make_DAG([('a', 'b'), ('a', 'c')]), df, methodtype='ml')
    missing = pd.DataFrame({'a': [None, None, 'x'], 'b': ['p', 'new', None], 'c': ['u', 'u', 'u']})
    logger = bn.get_logger()
    logger.setLevel(logging.WARNING)
    logger.addHandler(caplog.handler)
    try:
        out = bn.impute.network(missing, model)
    finally:
        logger.removeHandler(caplog.handler)
    assert out['a'].iloc[0] == 'x' and out['b'].iloc[2] == 'p'
    assert pd.isna(out['a'].iloc[1])
    assert '1 missing values could not be imputed' in caplog.text


@pytest.mark.parametrize('method', ['max', 'sample'])
def test_zero_probability_rows_remain_missing(caplog, method):
    df = pd.DataFrame({'a': ['x', 'y'] * 5, 'b': ['p', 'q'] * 5, 'c': ['u', 'v'] * 5})
    model = bn.parameter_learning.fit(bn.make_DAG([('a', 'b'), ('a', 'c')]), df, methodtype='ml')
    missing = pd.DataFrame({'a': [None, None, None], 'b': ['p', 'p', 'q'], 'c': ['u', 'v', 'v']})
    logger = bn.get_logger()
    logger.setLevel(logging.WARNING)
    logger.addHandler(caplog.handler)
    try:
        out = bn.impute.network(missing, model, method=method, seed=0)
    finally:
        logger.removeHandler(caplog.handler)
    assert pd.isna(out['a'].iloc[1])
    assert out['a'].iloc[[0, 2]].tolist() == ['x', 'y']
    assert '1 missing values could not be imputed' in caplog.text


def test_errors():
    df, model = _discrete()
    with pytest.raises(ValueError, match=r"missing in the dataframe: \['d'\]"):
        bn.impute.network(df.drop(columns='d'), model)
    with pytest.raises(ValueError, match='no parameters'):
        bn.impute.network(df, bn.structure_learning.fit(df[['b', 'd']]))


def test_mixed_with_too_many_combinations(monkeypatch):
    df, model = _mixed()
    missing = _mask(df, 0.3, 5).iloc[:40]
    exact = bn.impute.network(missing, model, n_samples=20000, seed=0)
    monkeypatch.setattr(bn.impute, '_MAX_COMBINATIONS', 0)
    out = bn.impute.network(missing, model, seed=0)
    assert (exact[['x', 'y']] - out[['x', 'y']]).abs().max(axis=None) < 0.2
    assert (exact[['g', 'h', 's']] == out[['g', 'h', 's']]).mean(axis=None) > 0.97
