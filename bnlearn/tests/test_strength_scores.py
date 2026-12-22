"""Tests for bootstrap strength, averaged network, arc strength, PC on mixed data, extra scores and tiers."""
import itertools
from math import factorial

import numpy as np
import pandas as pd
import pytest
from pgmpy.base import DAG

import bnlearn as bn
from bnlearn.CITests import mixed, pearsonr
from bnlearn.strength import _strength_threshold
from bnlearn.structure_learning import SetScoringType, _multinomial_regret


@pytest.fixture(scope='module')
def discrete():
    """A -> C <- B and C -> D. D is independent of A and B given C, and E is independent of all."""
    rng = np.random.default_rng(1)
    n = 2000
    A, B, E = rng.integers(0, 2, (3, n))
    C = ((A + B + (rng.random(n) < 0.1)) >= 2).astype(int)
    D = C ^ (rng.random(n) < 0.15)
    return pd.DataFrame({'A': A, 'B': B, 'C': C, 'D': D.astype(int), 'E': E})


@pytest.fixture(scope='module')
def mixed_data():
    """group -> x -> y <- z, y -> label. Discrete: group, label."""
    rng = np.random.default_rng(3)
    n = 1500
    group = rng.choice(['a', 'b', 'c'], n)
    x = 1.5 * (group == 'b') + 3 * (group == 'c') + rng.normal(size=n)
    z = rng.normal(size=n)
    y = x + 1.5 * z + rng.normal(size=n)
    label = np.where(y + rng.logistic(size=n) > 1.5, 'high', 'low')
    return pd.DataFrame({'group': group, 'x': x, 'z': z, 'y': y, 'label': label})


def _undirected(edges):
    return {frozenset(e) for e in edges}


# %% Bootstrap
def test_boot_strength(discrete):
    strength = bn.boot_strength(discrete, n_boot=15, seed=1)
    pd.testing.assert_frame_equal(strength, bn.boot_strength(discrete, n_boot=15, seed=1))
    assert list(strength.columns) == ['source', 'target', 'strength', 'direction']
    assert len(strength) == 5 * 4
    s = strength.set_index(['source', 'target'])
    # The v-structure A -> C <- B determines the directions, also of C -> D
    for edge in [('A', 'C'), ('B', 'C'), ('C', 'D')]:
        assert s.loc[edge, 'strength'] == 1
        assert s.loc[edge, 'direction'] > 0.8
        assert s.loc[edge[::-1], 'strength'] == 1
        assert np.isclose(s.loc[edge, 'direction'] + s.loc[edge[::-1], 'direction'], 1)
    model = bn.averaged_network(strength)
    assert set(model['model_edges']) == {('A', 'C'), ('B', 'C'), ('C', 'D')}
    assert set(model['adjmat'].columns) == set(discrete.columns)
    assert model['adjmat'].to_numpy().sum() == 3
    # Can be used as any other network
    fitted = bn.parameter_learning.fit(model, discrete)
    assert bn.inference.fit(fitted, variables=['D'], evidence={'A': 1, 'B': 1}).df['p'].iloc[1] > 0.5


def test_boot_strength_directions(discrete):
    df = discrete[['A', 'C']]
    kwargs = {'df': df, 'n_boot': 4, 'seed': 1}
    # A - C has no v-structure: the data can not tell the direction
    assert set(bn.boot_strength(**kwargs)['direction']) == {0.5}
    # Hill climbing does return a direction in every sample
    assert set(bn.boot_strength(cpdag=False, **{**kwargs, 'n_boot': 1})['direction']) == {0, 1}
    # Constraints do determine the direction
    for constraint in [{'black_list': [('A', 'C')]}, {'white_list': [('C', 'A')]}]:
        s = bn.boot_strength(bw_list_method='edges', **constraint, **kwargs).set_index(['source', 'target'])
        assert s.loc[('C', 'A'), 'direction'] == 1
    s = bn.boot_strength(fixed_edges=[('C', 'A')], **kwargs).set_index(['source', 'target'])
    assert s.loc[('C', 'A'), 'direction'] == 1


@pytest.mark.parametrize('kwargs', [{'methodtype': 'pc'}, {'methodtype': 'chow-liu', 'root_node': 'x'}, {'methodtype': 'direct-lingam'}])
def test_boot_strength_methods(mixed_data, discrete, kwargs):
    df = discrete.rename(columns={'A': 'x'}) if kwargs['methodtype'] == 'chow-liu' else mixed_data[['x', 'y', 'z']]
    strength = bn.boot_strength(df, n_boot=3, seed=0, **kwargs)
    assert strength['strength'].between(0, 1).all() and strength['strength'].max() == 1


def test_boot_strength_keeps_input(discrete):
    before = discrete.copy()
    bn.boot_strength(discrete, n_boot=1, n_samples=100, seed=0)
    pd.testing.assert_frame_equal(discrete, before)


def test_strength_threshold():
    # Example in Scutari and Nagarajan (2013): the three strongest edges are significant
    assert _strength_threshold(np.array([0.0460, 0.2242, 0.3921, 0.7689, 0.8935, 0.9439])) == 0.3921
    # Brute force on the definition
    rng = np.random.default_rng(0)
    grid = (np.arange(20000) + 0.5) / 20000
    for _ in range(20):
        p = np.sort(rng.integers(0, 21, 12) / 20)
        F = np.searchsorted(p, grid, side='right') / len(p)
        distance = {t: np.abs(F - t).mean() for t in np.unique(F)}
        t = F[np.searchsorted(grid, min(_strength_threshold(p), 1 - 1e-9), side='left')]
        assert np.isclose(distance[t], min(distance.values()), atol=1e-3)


def _table(directions):
    rows = [(i, j, s, d) for (i, j), (s, d) in directions.items()] + [(j, i, s, 1 - d) for (i, j), (s, d) in directions.items()]
    return pd.DataFrame(rows, columns=['source', 'target', 'strength', 'direction'])


def test_averaged_network_edge_cases():
    # Cycle: the weakest edge is left out
    cycle = _table({('A', 'B'): (1, 0.9), ('B', 'C'): (1, 0.8), ('C', 'A'): (0.9, 0.7)})
    assert set(bn.averaged_network(cycle, threshold=0.5)['model_edges']) == {('A', 'B'), ('B', 'C')}
    # Without directions no v-structure may be created
    chain = _table({('A', 'B'): (1, 0.5), ('C', 'B'): (1, 0.5), ('A', 'C'): (0, 0)})
    model = bn.averaged_network(chain, threshold=0.5)
    assert len(model['model_edges']) == 2
    assert set(model['model_edges']) != {('A', 'B'), ('C', 'B')}
    # An undirected cycle without chord has no extension without v-structures; all edges are kept and it is a DAG
    square = _table({('A', 'B'): (1, .5), ('B', 'C'): (1, .5), ('C', 'D'): (1, .5), ('D', 'A'): (1, .5), ('A', 'C'): (0, 0), ('B', 'D'): (0, 0)})
    assert len(bn.averaged_network(square, threshold=0.5)['model_edges']) == 4
    # Nothing above the threshold
    model = bn.averaged_network(chain, threshold=1)
    assert model['model_edges'] == [] and len(model['adjmat']) == 3


# %% Strength given the other parents
def test_arc_strength_test(discrete):
    # B - D is a redundant edge: B is associated with D, but not given C
    model = bn.make_DAG([('A', 'C'), ('B', 'C'), ('C', 'D'), ('B', 'D')])
    df = discrete.drop(columns='E')
    marginal = bn.independence_test(model, df)['independence_test'].set_index(['source', 'target'])
    out = bn.arc_strength(model, df)
    given = out['arc_strength'].set_index(['source', 'target'])
    assert marginal.loc[('B', 'D'), 'p_value'] < 0.001
    assert given.loc[('B', 'D'), 'p_value'] > 0.05
    assert not given.loc[('B', 'D'), 'stat_test']
    assert given.drop(index=[('B', 'D')])['stat_test'].all()
    pd.testing.assert_frame_equal(out['independence_test'], out['arc_strength'])
    assert 'arc_strength' not in model


@pytest.mark.parametrize('score', ['bic', 'qnml'])
def test_arc_strength_score(discrete, score):
    edges = [('A', 'C'), ('B', 'C'), ('C', 'D'), ('B', 'D')]
    table = bn.arc_strength(bn.make_DAG(edges), discrete, test=score)['arc_strength'].set_index(['source', 'target'])
    scorer = SetScoringType(discrete, score)[0]
    for edge in edges:
        without = DAG([e for e in edges if e != edge])
        without.add_nodes_from('ABCD')
        assert np.isclose(table.loc[edge, score], scorer.score(DAG(edges)) - scorer.score(without))
    assert table.loc[('B', 'D'), score] < 0 < table.loc[('C', 'D'), score]


def test_arc_strength_continuous_and_mixed(mixed_data):
    model = bn.make_DAG([('x', 'y'), ('z', 'y')], methodtype='bayes')
    table = bn.arc_strength(model, mixed_data)['arc_strength']
    assert 'pearsonr' in table.columns and table['stat_test'].all()
    # The same as the t-test of a regression coefficient
    import statsmodels.api as sm
    fit = sm.OLS(mixed_data['y'], sm.add_constant(mixed_data[['x', 'z']] + 5)).fit()
    r = table.set_index('source').loc['x', 'pearsonr']
    assert np.isclose(r * np.sqrt(fit.df_resid / (1 - r**2)), fit.tvalues['x'])

    model = bn.make_DAG([('group', 'x'), ('x', 'y'), ('z', 'y'), ('y', 'label'), ('group', 'y')])
    table = bn.arc_strength(model, mixed_data)['arc_strength'].set_index(['source', 'target'])
    assert 'mixed' in table.columns
    assert table.loc[('group', 'y'), 'p_value'] > 0.01
    assert table.drop(index=[('group', 'y')])['stat_test'].all()
    table = bn.arc_strength(model, mixed_data, test='bic-cg')['arc_strength'].set_index(['source', 'target'])
    assert table.loc[('group', 'y'), 'bic-cg'] < 0 < table.loc[('x', 'y'), 'bic-cg']


# %% Mixed test and PC
def test_mixed_equals_known_tests(mixed_data):
    from scipy import stats
    import statsmodels.formula.api as smf
    df = mixed_data.assign(shift=mixed_data['x'] + 100)
    # Discrete - continuous: one-way ANOVA
    stat, p, dof = mixed('group', 'z', [], df, boolean=False)
    anova = stats.f_oneway(*[g['z'] for _, g in df.groupby('group')])
    assert np.isclose(stat, anova.statistic) and np.isclose(p, anova.pvalue) and dof == 2
    # Discrete - continuous given both types: F-test
    stat, p, dof = mixed('label', 'y', ['group', 'shift'], df, boolean=False)
    f = smf.ols('y ~ C(group) + shift + C(label)', df).fit().compare_f_test(smf.ols('y ~ C(group) + shift', df).fit())
    assert np.isclose(stat, f[0]) and np.isclose(p, f[1]) and dof == 1
    # Discrete - discrete given continuous: likelihood ratio
    num = df.assign(label=(df['label'] == 'high').astype(int))
    stat, p, dof = mixed('group', 'label', ['x'], df, boolean=False)
    lr = 2 * (smf.logit('label ~ x + C(group)', num).fit(disp=0).llf - smf.logit('label ~ x', num).fit(disp=0).llf)
    assert np.isclose(stat, lr, atol=1e-3) and np.isclose(p, stats.chi2.sf(lr, 2), atol=1e-3) and dof == 2
    # Symmetric
    assert np.isclose(mixed('label', 'group', ['x'], df, boolean=False)[1], p)
    # Redundant variable: nothing left to test
    assert mixed('x', 'shift', ['shift2', 'group'], df.assign(shift2=df['shift']), boolean=False)[1] == 1


def test_mixed_is_calibrated():
    """The p-values are uniform if X and Y are independent given Z."""
    rejected = {'discrete': 0, 'continuous': 0}
    for seed in range(200):
        rng = np.random.default_rng(seed)
        z, w = rng.normal(size=300), rng.integers(0, 3, 300)
        x = (z + rng.logistic(size=300) > 0).astype(int)
        y = z + (w == 1) + rng.normal(size=300)
        df = pd.DataFrame({'x': x, 'yc': y, 'yd': (y > 0.5).astype(int), 'z': z, 'w': w})
        rejected['continuous'] += mixed('x', 'yc', ['z', 'w'], df, boolean=False)[1] < 0.05
        rejected['discrete'] += mixed('x', 'yd', ['z', 'w'], df, boolean=False)[1] < 0.05
    assert all(1 <= r <= 22 for r in rejected.values())


def test_pearsonr_with_intercept():
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    df = pd.DataFrame({'x': z + rng.normal(size=500) + 100, 'y': z + rng.normal(size=500) + 100, 'z': z})
    assert pearsonr('x', 'y', ['z'], df, boolean=False)[1] > 0.05


def test_pc_mixed(mixed_data):
    model = bn.structure_learning.fit(mixed_data, methodtype='pc', params_pc={'alpha': 0.01})
    true = [('group', 'x'), ('x', 'y'), ('z', 'y'), ('y', 'label')]
    assert _undirected(model['model_edges']) == _undirected(true)
    assert {('x', 'y'), ('z', 'y'), ('y', 'label')} <= set(model['model_edges'])
    # Parameters can be learned
    fitted = bn.parameter_learning.fit(model, mixed_data)
    assert fitted['config']['method'] == 'cg'


# %% Scores
def test_multinomial_regret():
    def brute_force(k, n):
        total = 0
        for h in itertools.product(range(n + 1), repeat=k):
            if sum(h) == n: total += factorial(n) * np.prod([(i / n) ** i / factorial(i) for i in h])
        return np.log(total)
    for k, n in [(2, 5), (3, 7), (5, 4)]:
        assert np.isclose(_multinomial_regret(k, n), brute_force(k, n))
    assert _multinomial_regret(1, 10) == _multinomial_regret(3, 0) == 0
    # Exact and approximation connect at 1000 states
    for n in [100, 10000]:
        steps = [_multinomial_regret(k, n) for k in (999, 1000, 1001)]
        assert np.isclose(steps[2] - steps[1], steps[1] - steps[0], rtol=0.5)


def test_scores_equal_definition(discrete):
    from scipy.special import gammaln
    df = discrete[['A', 'B', 'C']]
    n = len(df)
    counts = df.groupby(['A', 'B', 'C']).size().unstack(fill_value=0).to_numpy()
    loglik = np.sum(counts * np.log(np.maximum(counts, 1) / counts.sum(axis=1, keepdims=True)))
    score = lambda name, **kwargs: SetScoringType(df, name, **kwargs)[0].local_score('C', ['A', 'B'])
    assert np.isclose(score('fnml'), loglik - sum(_multinomial_regret(2, int(i)) for i in counts.sum(axis=1)))
    assert np.isclose(score('qnml'), loglik - _multinomial_regret(8, n) + _multinomial_regret(4, n))
    assert np.isclose(score('ebic'), loglik - 0.5 * 4 * np.log(n) - 0.5 * 2 * np.log(3))
    assert np.isclose(score('ebic', gamma=0), score('bic'))
    bdj = np.sum(gammaln(1) - gammaln(counts.sum(axis=1) + 1)) + np.sum(gammaln(counts + 0.5) - gammaln(0.5))
    assert np.isclose(score('bdj'), bdj)


@pytest.mark.parametrize('score', ['ebic', 'bdj', 'fnml', 'qnml'])
def test_scores_learn_structure(discrete, score):
    # Hill climbing can end in a local optimum with an extra edge A - B
    model = bn.structure_learning.fit(discrete, methodtype='hc', scoretype=score)
    true = _undirected([('A', 'C'), ('B', 'C'), ('C', 'D')])
    assert true <= _undirected(model['model_edges']) <= true | {frozenset('AB')}
    # The best network of all networks is the true one
    df = discrete[['A', 'B', 'C']]
    model = bn.structure_learning.fit(df, methodtype='ex', scoretype=score)
    assert set(model['model_edges']) == {('A', 'C'), ('B', 'C')}
    assert np.isfinite(bn.structure_scores(model, df, scoring_method=score)[score])


def test_qnml_score_equivalent(discrete):
    scorer = SetScoringType(discrete, 'qnml')[0]
    assert np.isclose(scorer.score(DAG([('A', 'C'), ('C', 'D')])), scorer.score(DAG([('D', 'C'), ('C', 'A')])))


def test_ebic_gaussian(mixed_data):
    df = mixed_data[['x', 'y', 'z']]
    model = bn.structure_learning.fit(df, methodtype='ex', scoretype='ebic-g')
    assert _undirected(model['model_edges']) == _undirected([('x', 'y'), ('z', 'y')])
    assert set(model['structure_scores']) == {'loglik-g', 'aic-g', 'bic-g'}
    scores = bn.structure_scores(model, df, scoring_method=['bic-g', 'ebic-g'])
    assert np.isclose(scores['bic-g'] - scores['ebic-g'], 0.5 * 2 * np.log(3))


# %% Tiers
def test_tiers2blacklist(discrete):
    assert set(bn.tiers2blacklist([['A', 'B'], ['C'], ['D']])) == {('C', 'A'), ('C', 'B'), ('D', 'A'), ('D', 'B'), ('D', 'C')}
    assert set(bn.tiers2blacklist(['A', 'B', 'C'])) == {('B', 'A'), ('C', 'A'), ('C', 'B')}
    with pytest.raises(ValueError):
        bn.tiers2blacklist([['A', 'B'], ['A']])
    # D before C: the edge can only be D -> C
    model = bn.structure_learning.fit(discrete, black_list=bn.tiers2blacklist([['D'], ['C'], ['A', 'B', 'E']]), bw_list_method='edges')
    assert ('D', 'C') in model['model_edges']
    assert not set(model['model_edges']) & {('C', 'D'), ('A', 'C'), ('B', 'C'), ('A', 'D'), ('B', 'D')}
