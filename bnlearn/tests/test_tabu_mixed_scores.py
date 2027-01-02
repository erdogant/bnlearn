"""Tests for tabu search and for the Conditional Gaussian scores on variables with a different scale."""
import itertools

import numpy as np
import pandas as pd
import pytest
from pgmpy.structure_score import AICCondGauss, BICCondGauss, LogLikelihoodCondGauss
from pgmpy.metrics import StructureScore

import bnlearn as bn
from bnlearn.structure_learning import SetScoringType


@pytest.fixture(scope='module')
def mixed_data():
    """group -> x -> y <- z, y -> label. w is independent. Discrete: group, label."""
    rng = np.random.default_rng(3)
    n = 800
    group = rng.choice(['a', 'b', 'c'], n)
    x = 0.5 * (group == 'b') + (group == 'c') + rng.normal(scale=0.5, size=n)
    z = rng.normal(scale=0.5, size=n)
    y = x + z + rng.normal(scale=0.5, size=n)
    label = np.where(y + rng.logistic(scale=0.3, size=n) > 0.5, 'high', 'low')
    return pd.DataFrame({'group': group, 'x': x, 'z': z, 'y': y, 'label': label, 'w': rng.normal(scale=0.5, size=n)})


FAMILIES = [('x', ()), ('x', ('group',)), ('y', ('x', 'z')), ('y', ('group', 'x')), ('label', ()), ('label', ('group',)), ('label', ('y',)), ('label', ('x', 'y', 'group'))]


def _undirected(edges):
    return {frozenset(e) for e in edges}


# %% Conditional Gaussian scores
@pytest.mark.parametrize('name, reference', [('loglik-cg', LogLikelihoodCondGauss), ('aic-cg', AICCondGauss), ('bic-cg', BICCondGauss)])
def test_cg_equals_pgmpy_on_small_values(mixed_data, name, reference):
    """pgmpy is correct as long as the densities are not very small, except for discrete variables with continuous parents."""
    ours, pgmpy = SetScoringType(mixed_data, name)[0], reference(mixed_data)
    for variable, parents in FAMILIES:
        if variable == 'label' and {'x', 'y'} & set(parents): continue
        assert np.isclose(ours.local_score(variable, parents), pgmpy.local_score(variable, parents))


@pytest.mark.parametrize('scale', [1e-4, 1000, 1e6])
def test_cg_does_not_depend_on_scale(mixed_data, scale):
    scaled = mixed_data.copy()
    scaled[['x', 'y', 'z', 'w']] = scaled[['x', 'y', 'z', 'w']] * scale + 5 * scale
    a, b = SetScoringType(mixed_data, 'loglik-cg')[0], SetScoringType(scaled, 'loglik-cg')[0]
    for variable, parents in FAMILIES:
        # The density of a continuous variable changes with the scale, for every set of parents
        shift = 0 if variable == 'label' else len(scaled) * np.log(scale)
        assert np.isclose(a.local_score(variable, parents) - shift, b.local_score(variable, parents))
    # Tabu search, because hc can choose another direction for edges with an equal score, due to rounding
    fit = lambda df, **kwargs: bn.structure_learning.fit(df, scoretype='bic-cg', methodtype='tabu', **kwargs)['model_edges']
    for kwargs in [{}, {'skeleton': 'mmpc'}, {'prior': 'vsp'}]:
        assert fit(scaled, **kwargs) == fit(mixed_data, **kwargs)


def test_cg_parent_increases_the_likelihood(mixed_data):
    """This is violated by the scores of pgmpy with large values."""
    scaled = mixed_data.copy()
    scaled[['x', 'y', 'z', 'w']] *= 1000
    score = SetScoringType(scaled, 'loglik-cg')[0]
    for parents in [('x',), ('x', 'z'), ('group', 'x', 'z')]:
        # Up to the correction for the degrees of freedom of the variance
        assert score.local_score('y', parents + ('w',)) > score.local_score('y', parents) - 2


def test_cg_true_network_with_large_values(mixed_data):
    scaled = mixed_data.copy()
    scaled[['x', 'y', 'z', 'w']] = scaled[['x', 'y', 'z', 'w']] * [1000, 50000, 200, 1e6] + 3000
    model = bn.structure_learning.fit(scaled, methodtype='tabu')
    assert model['config']['scoring'] == 'bic-cg'
    found, true = _undirected(model['model_edges']), _undirected([('group', 'x'), ('x', 'y'), ('z', 'y'), ('y', 'label')])
    assert true <= found
    assert model['model_edges'] == bn.structure_learning.fit(mixed_data, methodtype='tabu')['model_edges']
    # structure_scores uses the same score
    scorer = SetScoringType(scaled, 'bic-cg')[0]
    assert np.isclose(model['structure_scores']['bic-cg'], scorer.score(model['model']))
    # Small values: the same as pgmpy for a network without edges from continuous to discrete variables
    dag = bn.make_DAG([('group', 'x'), ('x', 'y'), ('z', 'y'), ('label', 'w')])
    scores = bn.structure_scores(dag, mixed_data, scoring_method='bic-cg')
    assert np.isclose(scores['bic-cg'], StructureScore(scoring_method='bic-cg').evaluate(mixed_data, dag['model']), rtol=1e-3)


def test_cg_difficult_data():
    """Outliers, a constant within a group, small groups and a deterministic relation give finite scores."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'g': ['a'] * 50 + ['b'] * 48 + ['c', 'd'], 'x': rng.lognormal(sigma=3, size=100)})
    df['copy'] = df['x'] * 2
    df['constant'] = np.where(df['g'] == 'a', 1.0, rng.normal(size=100))
    score = SetScoringType(df, 'bic-cg')[0]
    for variable in df.columns:
        others = [c for c in df.columns if c != variable]
        for parents in itertools.chain.from_iterable(itertools.combinations(others, k) for k in range(4)):
            assert np.isfinite(score.local_score(variable, parents))


@pytest.mark.parametrize('name', ['loglik-cg', 'aic-cg', 'bic-cg'])
def test_cg_categories_stored_as_numbers(mixed_data, name):
    """A category gives the same score when it is stored as text, integer or boolean."""
    coded = mixed_data.copy()
    coded['group'] = coded['group'].map({'a': 2, 'b': 0, 'c': 1}).astype(int)
    coded['label'] = coded['label'] == 'high'
    before = coded.copy()
    a, b = SetScoringType(mixed_data, name)[0], SetScoringType(coded, name)[0]
    for variable, parents in FAMILIES:
        assert np.isclose(a.local_score(variable, parents), b.local_score(variable, parents))
    pd.testing.assert_frame_equal(coded, before)


def test_cg_network_with_categories_stored_as_numbers():
    """The mean of x is not linear in the number of the group, and this edge was missed."""
    rng = np.random.default_rng(0)
    group = rng.integers(0, 3, 1000)
    x = np.array([0, 1.2, 0])[group] + rng.normal(size=1000)
    df = pd.DataFrame({'group': group, 'x': x, 'y': x + rng.normal(size=1000)})
    for methodtype in ['hc', 'tabu', 'mmhc']:
        edges = bn.structure_learning.fit(df, methodtype=methodtype)['model_edges']
        assert _undirected([('group', 'x'), ('x', 'y')]) <= _undirected(edges)
    # Integers with many distinct values, and floats, are continuous
    assert SetScoringType(df.assign(group=np.arange(1000)), 'bic-cg')[0].dtypes['group'] == 'N'
    assert SetScoringType(df.astype({'group': float}), 'bic-cg')[0].dtypes['group'] == 'N'


def test_cg_constant_groups():
    """Small groups in which a variable is constant do not increase the score, but a real relation is found."""
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({c: rng.integers(0, 4, n) for c in ['a', 'b', 'c']})
    df['x'] = np.where(rng.random(n) < 0.8, 0.0, rng.normal(size=n))
    score = SetScoringType(df, 'bic-cg')[0]
    assert score.local_score('x', ('a', 'b', 'c')) < score.local_score('x', ())
    df['off'] = rng.integers(0, 2, n)
    df['x'] = np.where(df['off'] == 1, 0.0, rng.normal(loc=1, size=n))
    assert ('off', 'x') in {tuple(sorted(e)) for e in bn.structure_learning.fit(df, methodtype='tabu')['model_edges']}


def _machine(seed, n=2000):
    """cooling -> temperature <- load, temperature -> failure -> alarm and downtime. The downtime has two peaks."""
    rng = np.random.default_rng(seed)
    cooling = rng.choice(['on', 'off'], size=n, p=[0.7, 0.3])
    load = rng.normal(50, 10, size=n)
    temperature = 30 + np.where(cooling == 'on', 0.4, 1.0) * load + rng.normal(scale=4, size=n)
    failure = np.where(rng.random(n) < 1 / (1 + np.exp(-(temperature - 70) / 4)), 'yes', 'no')
    alarm = np.where(rng.random(n) < np.where(failure == 'yes', 0.9, 0.05), 1, 0)
    downtime = np.where(failure == 'yes', rng.normal(8, 2, size=n), rng.normal(1, 0.3, size=n))
    return pd.DataFrame({'cooling': cooling, 'load': load, 'temperature': temperature, 'failure': failure, 'alarm': alarm, 'downtime': downtime})


def test_cg_discrete_child_is_a_probability():
    """The log-likelihood of a discrete variable can not be above zero, and more parents do not decrease it."""
    df = _machine(0)
    score = SetScoringType(df, 'loglik-cg')[0]
    for variable in ['cooling', 'failure', 'alarm']:
        others = [c for c in df.columns if c != variable]
        for k in range(4):
            for parents in itertools.combinations(others, k):
                value = score.local_score(variable, parents)
                assert value <= 0
                for parent in parents:
                    # Up to the convergence of the regression, if the states are almost separated
                    assert value >= score.local_score(variable, tuple(p for p in parents if p != parent)) - 0.5


def test_cg_equals_logistic_regression(mixed_data):
    """A discrete variable with continuous parents: one logistic regression for each state of the discrete parents."""
    from sklearn.linear_model import LogisticRegression
    ll, n_params = 0, 0
    for _, group in mixed_data.groupby('group'):
        X = group[['x', 'y']].to_numpy()
        P = LogisticRegression(C=1e8, max_iter=5000, tol=1e-8).fit(X, group['label']).predict_proba(X)
        ll += np.log(np.where(group['label'] == 'high', P[:, 0], P[:, 1])).sum()
        n_params += 3
    score = lambda name: SetScoringType(mixed_data, name)[0].local_score('label', ('x', 'y', 'group'))
    assert np.isclose(score('loglik-cg'), ll, atol=0.01)
    assert np.isclose(score('aic-cg'), ll - n_params, atol=0.01)
    assert np.isclose(score('bic-cg'), ll - n_params / 2 * np.log(len(mixed_data)), atol=0.01)


@pytest.mark.parametrize('methodtype', ['hc', 'tabu'])
def test_cg_no_false_edges_from_variables_with_two_peaks(methodtype):
    """The mixed scores rewarded edges from a continuous variable with two peaks to every related discrete variable."""
    true = _undirected([('cooling', 'temperature'), ('load', 'temperature'), ('temperature', 'failure'), ('failure', 'alarm'), ('failure', 'downtime')])
    for seed in range(5):
        found = _undirected(bn.structure_learning.fit(_machine(seed), methodtype=methodtype, scoretype='bic-cg')['model_edges'])
        assert true <= found
        assert len(found - true) <= 1


# %% Tabu search
def _random_network(seed, n=300, p=9):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, p), dtype=int)
    for j in range(p):
        parents = rng.permutation(j)[:rng.integers(0, 3)] if j > 0 else []
        logit = sum(rng.choice([-1, 1]) * 2.5 * (X[:, q] - 0.5) for q in parents) + np.zeros(n)
        X[:, j] = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(X, columns=list('ABCDEFGHI')[:p])[list(rng.permutation(list('ABCDEFGHI')[:p]))]


def test_tabu_is_never_worse_than_hc():
    n_better = 0
    for seed in range(15):
        df = _random_network(seed)
        hc = bn.structure_learning.fit(df, methodtype='hc', scoretype='k2')
        tabu = bn.structure_learning.fit(df, methodtype='tabu', scoretype='k2')
        gain = tabu['structure_scores']['k2'] - hc['structure_scores']['k2']
        assert gain > -1e-6
        n_better += gain > 1e-3
    assert n_better >= 3


def test_tabu_finds_the_best_network():
    """With few variables, the result is as good as the best of all networks."""
    for seed in range(6):
        df = _random_network(seed, p=4)
        best = bn.structure_learning.fit(df, methodtype='ex', scoretype='k2')['structure_scores']['k2']
        assert np.isclose(bn.structure_learning.fit(df, methodtype='tabu', scoretype='k2')['structure_scores']['k2'], best)


def test_tabu_output_and_reproducibility():
    df = _random_network(1)
    model = bn.structure_learning.fit(df, methodtype='tabu')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}
    assert model['config']['method'] == 'tabu'
    assert model['model_edges'] == bn.structure_learning.fit(df, methodtype='tabu')['model_edges']
    model = bn.parameter_learning.fit(model, df)
    assert np.isfinite(bn.cross_validate(df, methodtype='tabu', k=2, seed=0)['loss'])
    assert len(bn.boot_strength(df, n_boot=2, seed=0, methodtype='tabu')) == 9 * 8


def test_tabu_constraints():
    df = _random_network(2)
    fit = lambda **kwargs: set(bn.structure_learning.fit(df, methodtype='tabu', scoretype='aic', **kwargs)['model_edges'])
    free = fit()
    edge = sorted(free)[0]
    both = [edge, edge[::-1]]
    assert not fit(black_list=both, bw_list_method='edges') & set(both)
    white = [('A', 'B'), ('B', 'C'), ('C', 'D')]
    assert fit(white_list=white, bw_list_method='edges') <= set(white)
    assert {('A', 'I'), ('I', 'B')} <= fit(fixed_edges=[('A', 'I'), ('I', 'B')])
    edges = fit(max_indegree=1)
    assert max(pd.Series([j for _, j in edges]).value_counts()) == 1
    # max_iter steps of hill climbing, followed by max_iter steps of tabu search
    assert len(fit(max_iter=2)) <= 4
    assert len(fit(prior='vsp', prior_beta=1e-9)) < len(free)
    skeleton = bn.structure_learning.fit(df, methodtype='tabu', skeleton='mmpc')
    assert _undirected(skeleton['model_edges']) <= _undirected(skeleton['skeleton']['edges'])
    with pytest.raises(ValueError):
        fit(fixed_edges=[('A', 'B'), ('B', 'A')])


def test_tabu_start_dag():
    df = _random_network(3)
    start = bn.make_DAG([('A', 'B'), ('B', 'C')] + [('A', c) for c in 'DEFGHI'])
    before = set(start['model'].edges())
    model = bn.structure_learning.fit(df, methodtype='tabu', start_dag=start)
    assert set(start['model'].edges()) == before
    free = bn.structure_learning.fit(df, methodtype='tabu')
    assert np.isclose(model['structure_scores']['bic'], free['structure_scores']['bic'], rtol=0.01)


@pytest.mark.parametrize('methodtype', ['hc', 'tabu'])
@pytest.mark.parametrize('as_model', [False, True], ids=['dict', 'model'])
def test_start_dag_from_previous_fit(methodtype, as_model):
    df = pd.DataFrame([(0, 0)] * 30 + [(1, 1)] * 30 + [(0, 1)] * 3 + [(1, 0)] * 3, columns=['A', 'B'])
    cold = bn.structure_learning.fit(df, methodtype=methodtype)
    first = bn.structure_learning.fit(df, methodtype=methodtype, fixed_edges=[('B', 'A')])
    assert cold['model_edges'] == [('A', 'B')]
    assert first['model_edges'] == [('B', 'A')]
    assert first['structure_scores']['bic'] == pytest.approx(cold['structure_scores']['bic'])

    start = first['model'] if as_model else first
    warm = bn.structure_learning.fit(df, methodtype=methodtype, start_dag=start)
    assert warm['model_edges'] == [('B', 'A')]
