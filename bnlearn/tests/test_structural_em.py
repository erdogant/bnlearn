"""Tests for bn.structural_em and the drawn values of bn.impute.network(method='sample')."""
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

import bnlearn as bn


def _mask(df, fraction, seed):
    return df.mask(np.random.default_rng(seed).random(df.shape) < fraction)


# %% Draws of bn.impute.network
@pytest.mark.parametrize('max_combinations, n', [(10000, 20000), (0, 1500)])
def test_discrete_draws_follow_the_joint_posterior(monkeypatch, max_combinations, n):
    monkeypatch.setattr(bn.impute, '_MAX_COMBINATIONS', max_combinations)
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, 3000)
    b = np.where(rng.random(3000) < .8, a, 1 - a)
    c = np.where(rng.random(3000) < .7, a ^ b, rng.integers(0, 2, 3000))
    df = pd.DataFrame({'a': a, 'b': b, 'c': c})
    model = bn.parameter_learning.fit(bn.make_DAG([('a', 'b'), ('a', 'c'), ('b', 'c')]), df, methodtype='ml')
    gaps = pd.DataFrame({'a': np.full(n, np.nan), 'b': np.nan, 'c': 1})
    out = bn.impute.network(gaps, model, method='sample', seed=1)
    truth = df[df['c'] == 1].value_counts(['a', 'b'], normalize=True)
    found = out.astype(int).value_counts(['a', 'b'], normalize=True)
    assert (found - truth).abs().max() < (0.015 if n > 10000 else 0.05)


def test_continuous_draws_follow_the_joint_posterior():
    params = {'a': {'intercept': 1, 'std': 1}, 'b': {'intercept': 0, 'coef': {'a': 2}, 'std': 1}, 'c': {'intercept': 0, 'coef': {'a': 1, 'b': -1}, 'std': .5}}
    model = bn.make_DAG([('a', 'b'), ('a', 'c'), ('b', 'c')], CPD=params)
    out = bn.impute.network(pd.DataFrame({'a': np.full(40000, np.nan), 'b': np.nan, 'c': 0.5}), model, method='sample', seed=1)
    cov = np.array([[1, 2, -1], [2, 5, -3], [-1, -3, 2 + .25]])
    gain = cov[:2, 2] / cov[2, 2]
    np.testing.assert_allclose(out[['a', 'b']].mean(), np.array([1, 2]) + gain * (0.5 + 1), atol=0.03)
    np.testing.assert_allclose(out[['a', 'b']].cov(), cov[:2, :2] - np.outer(gain, cov[2, :2]), atol=0.03)


def test_mixed_draws_agree_with_inference():
    from pgmpy.factors.discrete import TabularCPD
    # x is hidden behind a discrete child, which requires the weighted samples
    params = {'d': TabularCPD('d', 2, [[.4], [.6]], state_names={'d': ['p', 'q']}), 'x': {'p': {'intercept': 0, 'std': 1}, 'q': {'intercept': 2, 'std': 1}},
              'y': {'intercept': {0: 0, 1: -1}, 'coef': {'x': {0: 0, 1: 1.5}}}}
    model = bn.make_DAG([('d', 'x'), ('x', 'y')], CPD=params)
    n = 20000
    out = bn.impute.network(pd.DataFrame({'d': np.full(n, None, dtype=object), 'x': np.nan, 'y': 1}), model, method='sample', seed=1, n_samples=2000)
    q = bn.inference.fit(model, variables=['x'], evidence={'y': 1}, n_samples=200000, seed=1, verbose=0)
    p = bn.inference.fit(model, variables=['d'], evidence={'y': 1}, n_samples=200000, seed=1, verbose=0)
    assert abs((out['d'] == 'q').mean() - p.df.set_index('d')['p']['q']) < 0.02
    assert abs(out['x'].mean() - q.means['x']) < 0.05 and abs(out['x'].std() - q.stds['x']) < 0.05


def test_unknown_method():
    with pytest.raises(ValueError, match='method'):
        bn.impute.network(pd.DataFrame({'a': [1]}), {}, method='mean')


# %% Structural EM
def _continuous(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = {'a': rng.normal(size=n), 'b': rng.normal(size=n)}
    v['c'] = v['a'] + v['b'] + rng.normal(size=n)
    v['d'] = 1.2 * v['c'] + rng.normal(size=n)
    v['e'] = -v['c'] + rng.normal(size=n)
    v['f'] = v['d'] - v['b'] + rng.normal(size=n)
    return pd.DataFrame(v), [('a', 'c'), ('b', 'c'), ('c', 'd'), ('c', 'e'), ('d', 'f'), ('b', 'f')]


def test_better_than_complete_rows():
    better = []
    for seed in range(4):
        df, edges = _continuous(seed=seed)
        gaps = _mask(df, 0.4, seed)
        truth = bn.make_DAG(edges)
        em = bn.structural_em(gaps, seed=1)
        rows = gaps.dropna()
        assert len(rows) < 80
        better.append(bn.shd(truth, bn.structure_learning.fit(rows)) - bn.shd(truth, em))
        # Observed values are not changed
        done = em['structural_em']['df']
        assert not done.isna().any(axis=None)
        pd.testing.assert_frame_equal(done.where(gaps.notna()), gaps)
    assert np.mean(better) > 2


def test_types_seed_and_input():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({'i': rng.integers(0, 3, n), 'b': rng.random(n) < .5, 's': rng.choice(['x', 'y'], n)})
    df['x'] = df['i'] * 2 + rng.normal(size=n)
    df['t'] = np.where(rng.random(n) < .9, df['b'], ~df['b'])
    gaps = _mask(df, 0.15, 2)
    copy = gaps.copy()
    models = [bn.structural_em(gaps, seed=3, methodtype='hc', black_list=[('i', 'x')], bw_list_method='edges') for _ in range(2)]
    pd.testing.assert_frame_equal(gaps, copy)
    done = models[0]['structural_em']['df']
    assert done['i'].dtype.kind == 'i' and done['b'].dtype == bool and done['x'].dtype == float and set(done['s']) == {'x', 'y'}
    pd.testing.assert_frame_equal(done, models[1]['structural_em']['df'])
    assert ('x', 'i') in models[0]['model_edges'] and ('i', 'x') not in models[0]['model_edges']
    assert {frozenset(e) for e in models[0]['model_edges']} == {frozenset(('i', 'x')), frozenset(('b', 't'))}
    assert models[0]['structural_em']['converged'] and models[0]['structural_em']['history']['n_edges_changed'].iloc[-1] == 0
    # The result can be used as any other model
    q = bn.inference.fit(models[0], variables=['x'], evidence={'i': 2}, seed=1, verbose=0)
    assert abs(q.means['x'] - 4) < 0.5


def test_hidden_variable_is_found():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 2, 1500)
    df = pd.DataFrame({f'x{i}': rng.normal(size=1500) + 2 * h * (-1) ** i for i in range(5)})
    assert len(bn.structure_learning.fit(df)['model_edges']) >= 8
    model = bn.structural_em(df, hidden={'H': 2}, seed=1)
    assert len(model['model_edges']) == 5 and all('H' in edge for edge in model['model_edges'])
    agree = (model['structural_em']['df']['H'] == h).mean()
    assert max(agree, 1 - agree) > 0.95


def test_penalty_for_missing_values():
    # The penalty increases with the number of rows in which one of the two is missing. It is 0 for complete columns.
    n = 1000
    missing = pd.DataFrame({'a': np.zeros(n, bool), 'b': np.zeros(n, bool), 'c': np.arange(n) < 500, 'h': True})
    prior_beta = sys.modules['bnlearn.structural_em']._prior_missing(missing, {'h': 2})
    weights = bn.structure_learning._prior_weights(['a', 'b', 'c'], 'cs', prior_beta)
    assert np.isclose(weights[('a', 'b')], 0) and np.isclose(weights[('b', 'a')], 0)
    assert np.isclose(weights[('a', 'c')], -np.log(n) / 2) and np.isclose(weights[('c', 'a')], -np.log(n) / 2)
    # An own prior, and a method that does not use a score
    df = _mask(_continuous(300)[0], 0.1, 1)
    assert bn.structural_em(df, seed=1, max_iter=2, prior='vsp')['structural_em']['history'] is not None
    assert len(bn.structural_em(df, seed=1, max_iter=2, methodtype='pc')['adjmat']) == 6


def test_wrong_input():
    df = pd.DataFrame({'a': [1, 0, 1], 'b': [0, 1, 1]})
    with pytest.raises(ValueError, match='no missing values'):
        bn.structural_em(df)
    with pytest.raises(ValueError, match='already'):
        bn.structural_em(df, hidden={'a': 2})
    with pytest.raises(ValueError, match='at least 2'):
        bn.structural_em(df, hidden={'h': 1})
    with pytest.raises(ValueError, match='No values'):
        bn.structural_em(df.assign(c=np.nan))
