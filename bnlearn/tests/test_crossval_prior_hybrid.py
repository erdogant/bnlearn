"""Tests for cross-validation, prior beliefs on edges, and hybrid structure learning."""
import itertools

import numpy as np
import pandas as pd
import pytest
from pgmpy.base import DAG
from scipy.stats import norm

import bnlearn as bn
from bnlearn.crossval import _loglik, _prediction_loss
from bnlearn.skeleton import learn_skeleton
from bnlearn.structure_learning import PriorScore, SetScoringType, _prior_weights


def _asia(n, seed=0):
    """Samples from the asia network (Lauritzen and Spiegelhalter), with a more frequent visit to asia and tuberculosis."""
    rng = np.random.default_rng(seed)
    draw = lambda p: (rng.random(n) < p).astype(int)
    asia, smoke = draw(0.3), draw(0.5)
    tub, lung, bronc = draw(np.where(asia, 0.4, 0.05)), draw(np.where(smoke, 0.3, 0.05)), draw(np.where(smoke, 0.6, 0.3))
    either = tub | lung
    xray = draw(np.where(either, 0.95, 0.05))
    dysp = draw(np.select([(either == 1) & (bronc == 1), either == 1, bronc == 1], [0.95, 0.6, 0.7], 0.1))
    return pd.DataFrame({'asia': asia, 'tub': tub, 'smoke': smoke, 'lung': lung, 'bronc': bronc, 'either': either, 'xray': xray, 'dysp': dysp})


ASIA_EDGES = [('asia', 'tub'), ('tub', 'either'), ('lung', 'either'), ('smoke', 'lung'), ('smoke', 'bronc'), ('bronc', 'dysp'), ('either', 'dysp'), ('either', 'xray')]


@pytest.fixture(scope='module')
def asia():
    return _asia(3000)


@pytest.fixture(scope='module')
def mixed_data():
    """group -> x -> y <- z, y -> label. Discrete: group, label."""
    rng = np.random.default_rng(3)
    n = 600
    group = rng.choice(['a', 'b', 'c'], n)
    x = 1.5 * (group == 'b') + 3 * (group == 'c') + rng.normal(size=n)
    z = rng.normal(size=n)
    y = x + 1.5 * z + rng.normal(size=n)
    label = np.where(y + rng.logistic(size=n) > 1.5, 'high', 'low')
    return pd.DataFrame({'group': group, 'x': x, 'z': z, 'y': y, 'label': label})


MIXED_EDGES = [('group', 'x'), ('x', 'y'), ('z', 'y'), ('y', 'label')]


def _undirected(edges):
    return {frozenset(e) for e in edges}


# %% Cross-validation
def test_loglik_discrete(asia):
    df = asia[['smoke', 'lung', 'bronc']]
    model = bn.parameter_learning.fit(bn.make_DAG([('smoke', 'lung'), ('smoke', 'bronc')]), df)
    loglik = _loglik(model, df)
    # The probabilities of all combinations add up to one
    grid = pd.DataFrame(list(itertools.product([0, 1], repeat=3)), columns=df.columns)
    assert np.isclose(np.exp(_loglik(model, grid)).sum(), 1)
    # Equal to inference
    q = bn.inference.fit(model, variables=['smoke', 'lung', 'bronc'], evidence={}).df
    p = q.set_index(['smoke', 'lung', 'bronc'])['p']
    assert np.allclose(np.exp(loglik[:20]), [p[tuple(row)] for row in df.iloc[:20].to_numpy()], atol=1e-3)
    # Unknown state
    assert np.isnan(_loglik(model, pd.DataFrame({'smoke': [0, 0], 'lung': [0, 7], 'bronc': [0, 0]}))).tolist() == [False, True]


def test_loglik_continuous_and_mixed(mixed_data):
    from scipy.stats import multivariate_normal
    df = mixed_data[['x', 'y', 'z']]
    dag = bn.make_DAG([('x', 'y'), ('z', 'y'), ('x', 'z')], methodtype='bayes')
    # A complete network is the same as a multivariate normal distribution (the variance is estimated with n - parameters)
    loglik = _loglik(bn.parameter_learning.fit(dag, df), df)
    assert np.allclose(loglik, multivariate_normal(df.mean(), np.cov(df.T, bias=True)).logpdf(df), atol=0.05)

    df = mixed_data[['group', 'x']]
    model = bn.parameter_learning.fit(bn.make_DAG([('group', 'x')], methodtype='bayes'), df, discrete_method='ml')
    g = df.groupby('group')['x']
    expected = np.log(df['group'].map(df['group'].value_counts(normalize=True))) + norm.logpdf(df['x'], g.transform('mean'), g.transform('std', ddof=0))
    assert np.allclose(_loglik(model, df), expected)


def test_cv_folds(asia):
    df = asia.iloc[:103]
    dag = bn.make_DAG(ASIA_EDGES)
    out = bn.cross_validate(df, model=dag, k=5, runs=2, seed=1, params_parameter={'methodtype': 'bayes'})
    folds = out['folds']
    assert len(folds) == 10
    assert folds.groupby('run')[['n', 'n_skipped']].sum().sum(axis=1).tolist() == [103, 103]
    assert np.isclose(out['loss'], np.average(folds['loss'], weights=folds['n']))
    pd.testing.assert_frame_equal(folds, bn.cross_validate(df, model=dag, k=5, runs=2, seed=1)['folds'])


def test_cv_does_not_use_the_test_rows():
    """Noise can not be predicted: a network with many edges fits the data better, but new data worse."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(60, 8)), columns=list('ABCDEFGH'))
    empty = bn.averaged_network(pd.DataFrame([(i, j, 0.0, 0.0) for i, j in itertools.permutations(df.columns, 2)], columns=['source', 'target', 'strength', 'direction']), threshold=0.5)
    full = bn.make_DAG(list(itertools.combinations(df.columns, 2)), methodtype='bayes')
    in_sample = {name: -_loglik(bn.parameter_learning.fit(m, df), df).mean() for name, m in [('empty', empty), ('full', full)]}
    assert in_sample['full'] < in_sample['empty']
    assert bn.cross_validate(df, model=full, seed=1)['loss'] > bn.cross_validate(df, model=empty, seed=1)['loss'] > in_sample['empty']


def test_cv_true_network_is_best(asia, mixed_data):
    truth = bn.cross_validate(asia, model=bn.make_DAG(ASIA_EDGES), seed=1, k=3)['loss']
    wrong = bn.make_DAG([e for e in ASIA_EDGES if e != ('smoke', 'lung')] + [('asia', 'smoke')])
    assert truth < bn.cross_validate(asia, model=wrong, seed=1, k=3)['loss']
    truth = bn.cross_validate(mixed_data, model=bn.make_DAG(MIXED_EDGES, methodtype='bayes'), seed=1, k=3)['loss']
    wrong = bn.make_DAG([('group', 'x'), ('x', 'y'), ('y', 'label'), ('x', 'z')], methodtype='bayes')
    assert truth < bn.cross_validate(mixed_data, model=wrong, seed=1, k=3)['loss']


@pytest.mark.parametrize('kwargs', [{}, {'methodtype': 'pc'}, {'methodtype': 'mmhc'}, {'methodtype': 'nb', 'root_node': 'smoke'}, {'methodtype': 'cl', 'root_node': 'smoke'}])
def test_cv_methods(asia, kwargs):
    out = bn.cross_validate(asia.iloc[:500], k=2, seed=0, **kwargs)
    assert np.isfinite(out['loss'])


def test_cv_lingam(mixed_data):
    assert np.isfinite(bn.cross_validate(mixed_data[['x', 'y', 'z']], k=2, seed=0, methodtype='direct-lingam')['loss'])


def test_cv_prediction_equals_predict(asia, mixed_data):
    # Discrete
    model = bn.parameter_learning.fit(bn.make_DAG(ASIA_EDGES), asia)
    df = asia.iloc[:200]
    expected = bn.predict(model, df, variables='dysp')['dysp'].to_numpy() != df['dysp'].to_numpy()
    assert np.array_equal(_prediction_loss(model, df, 'dysp'), expected.astype(float))
    # Mixed: discrete and continuous target
    model = bn.parameter_learning.fit(bn.make_DAG(MIXED_EDGES, methodtype='bayes'), mixed_data)
    df = mixed_data.iloc[:30]
    expected = bn.predict(model, df, variables='label', seed=1)['label'].to_numpy() != df['label'].to_numpy()
    assert np.array_equal(_prediction_loss(model, df, 'label'), expected.astype(float))
    expected = (bn.predict(model, df, variables='x', seed=0)['x'].to_numpy() - df['x'].to_numpy()) ** 2
    assert np.allclose(_prediction_loss(model, df, 'x'), expected)


def test_cv_prediction(asia, mixed_data):
    # Better than always the most frequent state
    out = bn.cross_validate(asia, model=bn.make_DAG(ASIA_EDGES), loss='pred', target='dysp', k=3, seed=0)
    assert out['loss'] < 0.25 < min(asia['dysp'].mean(), 1 - asia['dysp'].mean())
    # y = x + 1.5 z + noise with variance 1
    dag = bn.make_DAG([('x', 'y'), ('z', 'y')], methodtype='bayes')
    out = bn.cross_validate(mixed_data, model=dag, loss='pred', target='y', k=5, seed=0)
    assert 0.8 < out['loss'] < 1.2


def test_cv_skipped_rows():
    df = pd.DataFrame({'A': [0, 1] * 20, 'B': [0, 1, 1, 0] * 10}).astype(str)
    df.loc[3, 'A'] = 'rare'
    out = bn.cross_validate(df, model=bn.make_DAG([('A', 'B')]), k=4, seed=0)
    assert out['folds']['n_skipped'].sum() == 1
    assert np.isfinite(out['loss'])


def test_cv_wrong_input(asia):
    dag = bn.make_DAG([('smoke', 'lung')])
    for kwargs in [{'loss': 'x'}, {'loss': 'pred'}, {'loss': 'pred', 'target': 'x'}, {'k': 1}, {'model': dag, 'methodtype': 'hc'}, {'model': bn.make_DAG([('A', 'B')])}]:
        with pytest.raises(ValueError):
            bn.cross_validate(asia, **kwargs)


def test_log_likelihood(asia, mixed_data):
    train, test = asia.iloc[:2000], asia.iloc[2000:]
    model = bn.parameter_learning.fit(bn.make_DAG(ASIA_EDGES), train, methodtype='bayes', scoretype='dirichlet', smooth=0.5)
    # Product of the probabilities in the tables
    expected = [sum(np.log(cpd.get_value(**{v: row[v] for v in cpd.variables})) for cpd in model['model'].get_cpds()) for row in test.iloc[:50].to_dict('records')]
    values = bn.log_likelihood(model, test)
    assert values.shape == (1000,)
    assert np.allclose(values[:50], expected)
    # The order of the columns and other columns do not matter
    assert np.allclose(bn.log_likelihood(model, test[test.columns[::-1]].assign(other=1)), values)
    # A state that is not in the training data
    values = bn.log_likelihood(model, test.iloc[:3].assign(smoke=[0, 1, 2]))
    assert np.isnan(values).tolist() == [False, False, True]
    # Mixed data
    model = bn.parameter_learning.fit(bn.make_DAG(MIXED_EDGES, methodtype='bayes'), mixed_data)
    assert np.isfinite(bn.log_likelihood(model, mixed_data)).all()
    with pytest.raises(ValueError, match='missing'):
        bn.log_likelihood(model, mixed_data.drop(columns='x'))


# %% Prior
def test_prior_is_a_probability():
    """The weights give the same ratios between networks as the definition of the priors."""
    nodes = list('ABC')
    edges = [('A', 'B'), ('C', 'B')]
    total = lambda weights, e: sum(weights[i] for i in e)
    # vsp: every candidate parent is included with probability beta, 1/(n-1) by default
    w = _prior_weights(nodes, 'vsp', 0.2)
    assert np.isclose(total(w, edges), np.log(0.2**2 * 0.8**4) - np.log(0.8**6))
    assert np.isclose(_prior_weights(list('ABCDE'), 'vsp')[('A', 'B')], np.log(0.25 / 0.75))
    # marginal: 1/4 in each direction and 1/2 for no edge
    w = _prior_weights(nodes, 'marginal')
    assert np.isclose(total(w, edges), np.log(0.25**2 * 0.5) - np.log(0.5**3))
    # cs
    w = _prior_weights(nodes, 'cs', {('A', 'B'): 0.8, ('A', 'C'): 0.5, ('C', 'A'): 0.3})
    assert np.isclose(w[('A', 'B')], np.log(0.8 / 0.1)) and np.isclose(w[('B', 'A')], 0)
    assert np.isclose(w[('A', 'C')], np.log(0.5 / 0.2)) and np.isclose(w[('C', 'A')], np.log(0.3 / 0.2))
    assert w[('B', 'C')] == w[('C', 'B')] == 0


@pytest.mark.parametrize('methodtype', ['hc', 'ex'])
def test_prior_neutral(asia, methodtype):
    df = asia[['smoke', 'lung', 'bronc', 'dysp']]
    expected = bn.structure_learning.fit(df, methodtype=methodtype)
    third = {(i, j): 1 / 3 for i, j in itertools.permutations(df.columns, 2)}
    for beta in [{}, third]:
        model = bn.structure_learning.fit(df, methodtype=methodtype, prior='cs', prior_beta=beta)
        assert model['model_edges'] == expected['model_edges']
        assert model['structure_scores'] == expected['structure_scores']


def test_prior_changes_the_network():
    """A weak association is found, or not, depending on the prior. The direction follows the prior as well."""
    rng = np.random.default_rng(0)
    A = rng.integers(0, 2, 300)
    df = pd.DataFrame({'A': A, 'B': A ^ (rng.random(300) < 0.42), 'C': rng.integers(0, 2, 300)}).astype(int)
    fit = lambda beta, scoretype='bic': bn.structure_learning.fit(df, scoretype=scoretype, prior='cs', prior_beta=beta)['model_edges']
    for score in ['bic', 'bdeu', 'qnml']:
        assert fit({('A', 'B'): 0.99}, score) == [('A', 'B')]
        assert fit({('B', 'A'): 0.99}, score) == [('B', 'A')]
        assert fit({('A', 'B'): 1e-6, ('B', 'A'): 1e-6}, score) == []


def test_prior_loses_from_data(asia):
    """With a strong association in the data, a belief against the edge has no effect."""
    model = bn.structure_learning.fit(asia, prior='cs', prior_beta={('either', 'xray'): 0.01, ('xray', 'either'): 0.01})
    assert frozenset(('either', 'xray')) in _undirected(model['model_edges'])


@pytest.mark.parametrize('prior', ['vsp', 'marginal'])
def test_prior_sparsity(prior):
    df = pd.DataFrame(np.random.default_rng(1).normal(size=(50, 8)), columns=list('ABCDEFGH'))
    n_edges = [len(bn.structure_learning.fit(df, scoretype='aic-g', prior=prior, prior_beta=b)['model_edges']) for b in (0.001, 0.5, 0.95)]
    assert n_edges[0] == 0 and n_edges[0] < n_edges[1] < n_edges[2]


def test_prior_mixed_and_bootstrap(mixed_data):
    df = mixed_data[['group', 'x']]
    model = bn.structure_learning.fit(df, prior='cs', prior_beta={('x', 'group'): 0.99})
    assert model['model_edges'] == [('x', 'group')]
    # The belief about the direction is not lost in the bootstrap
    s = bn.boot_strength(df, n_boot=3, seed=0, prior='cs', prior_beta={('x', 'group'): 0.99}).set_index(['source', 'target'])
    assert s.loc[('x', 'group'), 'direction'] == 1


def test_prior_score(asia):
    df = asia[['smoke', 'lung', 'bronc']]
    base = SetScoringType(df, 'bdeu')[0]
    weights = _prior_weights(df.columns, 'vsp', 0.1)
    dag = DAG([('smoke', 'lung'), ('smoke', 'bronc')])
    assert np.isclose(PriorScore(base, weights, df).score(dag), base.score(dag) + 2 * np.log(1 / 9))


def test_prior_wrong_input(asia):
    for kwargs in [{'prior': 'x'}, {'prior': 'cs'}, {'prior': 'cs', 'prior_beta': {('x', 'y'): 0.5}},
                   {'prior': 'cs', 'prior_beta': {('smoke', 'lung'): 1}}, {'prior': 'cs', 'prior_beta': {('smoke', 'lung'): 0.6, ('lung', 'smoke'): 0.6}},
                   {'prior': 'vsp', 'prior_beta': 1.5}, {'prior': 'vsp', 'methodtype': 'pc'}]:
        with pytest.raises(ValueError):
            bn.structure_learning.fit(asia, **kwargs)


# %% Hybrid
@pytest.mark.parametrize('method', ['mmpc', 'hpc', 'pc'])
def test_skeleton_of_asia(asia, method):
    out = learn_skeleton(asia, method, 'chi_square', alpha=0.01)
    found, true = _undirected(out['edges']), _undirected(ASIA_EDGES)
    # The deterministic relation (either = tub or lung) hides some edges, which is known for this network
    assert found <= true | {frozenset(('tub', 'lung'))}
    assert len(found & true) >= 5
    assert out['adjmat'].equals(out['adjmat'].T) and out['adjmat'].to_numpy().sum() == 2 * len(out['edges'])


@pytest.mark.parametrize('method', ['mmpc', 'hpc', 'pc'])
def test_skeleton_continuous(method):
    """All edges are found in networks without deterministic relations."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        A, B = rng.normal(size=(2, 3000))
        C = A + B + rng.normal(size=3000)
        D = C + rng.normal(size=3000)
        E = D + 0.5 * A + rng.normal(size=3000)
        df = pd.DataFrame({'E': E, 'D': D, 'C': C, 'B': B, 'A': A, 'F': rng.normal(size=3000)})
        found = _undirected(learn_skeleton(df, method, 'pearsonr', alpha=0.001)['edges'])
        assert found == _undirected([('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E'), ('A', 'E')])


@pytest.mark.parametrize('methodtype, skeleton', [('mmhc', 'mmpc'), ('h2pc', 'hpc'), ('rsmax2', 'pc')])
def test_hybrid(asia, mixed_data, methodtype, skeleton):
    model = bn.structure_learning.fit(asia, methodtype=methodtype)
    assert model['config']['method'] == methodtype and model['config']['skeleton'] == skeleton
    assert _undirected(model['model_edges']) <= _undirected(model['skeleton']['edges'])
    # The same as hill climbing with the skeleton
    same = bn.structure_learning.fit(asia, methodtype='hc', skeleton=skeleton)
    assert same['model_edges'] == model['model_edges']
    # Mixed data
    model = bn.structure_learning.fit(mixed_data, methodtype=methodtype, params_pc={'alpha': 0.01})
    assert _undirected(model['model_edges']) == _undirected(MIXED_EDGES)
    # Continue with the network, with all functions
    model = bn.parameter_learning.fit(model, mixed_data)
    assert model['config']['method'] == 'cg'


def test_hybrid_constraints(asia):
    model = bn.structure_learning.fit(asia, methodtype='mmhc', black_list=[('smoke', 'bronc')], bw_list_method='edges', fixed_edges=[('asia', 'smoke')])
    assert ('asia', 'smoke') in model['model_edges'] and ('bronc', 'smoke') in model['model_edges']
    with pytest.raises(ValueError):
        bn.structure_learning.fit(asia, methodtype='mmhc', skeleton='pc')
    assert bn.structure_learning.fit(asia, methodtype='rsmax2', skeleton='hpc')['config']['skeleton'] == 'hpc'


def test_hybrid_no_edges():
    df = pd.DataFrame(np.random.default_rng(5).normal(size=(200, 3)), columns=list('ABC'))
    for methodtype in ['mmhc', 'h2pc', 'rsmax2']:
        model = bn.structure_learning.fit(df, methodtype=methodtype, params_pc={'alpha': 0.001})
        assert model['model_edges'] == [] and len(model['adjmat']) == 3
