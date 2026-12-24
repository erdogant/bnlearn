"""Tests for bge, ebic-cg, random restarts, discretization without a graph, dedup and sid."""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_t

import bnlearn as bn
from bnlearn.structure_learning import BGe, SetScoringType


def _adjmat(edges, nodes):
    adjmat = pd.DataFrame(False, index=nodes, columns=nodes)
    for i, j in edges: adjmat.loc[i, j] = True
    return adjmat


def _gaussian(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(3, 2, n)
    b = 2 * a + rng.normal(0, 1, n)
    c = rng.normal(0, 1, n)
    d = b - 3 * c + rng.normal(0, 1, n)
    return pd.DataFrame({'a': a, 'b': b, 'c': c, 'd': d})


# %% bge
def test_bge_equals_the_product_of_student_t_predictions():
    # The marginal likelihood of a complete network is the product of the predictive distributions of the rows, given the
    # previous rows. With a normal-Wishart prior these are multivariate Student-t distributions.
    df = _gaussian(n=12)[['a', 'b', 'd']]
    X = df.to_numpy()
    p = 3
    for iss_mu, iss_w in ((1, None), (2.5, 9)):
        score = BGe(df, iss_mu=iss_mu, iss_w=iss_w)
        nu = iss_w or p + 2
        T = iss_mu * (nu - p - 1) / (iss_mu + 1) * np.diag(X.var(axis=0))
        mean, kappa, expected = X.mean(axis=0), iss_mu, 0
        for x in X:
            dof = nu - p + 1
            expected += multivariate_t.logpdf(x, loc=mean, shape=T * (kappa + 1) / (kappa * dof), df=dof)
            T = T + kappa / (kappa + 1) * np.outer(x - mean, x - mean)
            mean, kappa, nu = (kappa * mean + x) / (kappa + 1), kappa + 1, nu + 1
        dag = [('a', []), ('b', ['a']), ('d', ['a', 'b'])]
        assert sum(score.local_score(v, pa) for v, pa in dag) == pytest.approx(expected, rel=1e-10)


def test_bge_is_score_equivalent_and_independent_of_units():
    df = _gaussian()
    def total(data, edges):
        return bn.structure_scores(bn.make_DAG(edges, isolated_nodes=['a', 'b', 'c', 'd']), data, scoring_method='bge')['bge']
    assert total(df, [('a', 'b'), ('b', 'd')]) == pytest.approx(total(df, [('b', 'a'), ('b', 'd')]))
    assert total(df, [('a', 'b')]) != pytest.approx(total(df, [('a', 'c')]))
    scaled = df * [1e6, 1e-6, 1, 1]
    gain = total(df, [('a', 'b')]) - total(df, [('a', 'c')])
    assert total(scaled, [('a', 'b')]) - total(scaled, [('a', 'c')]) == pytest.approx(gain)


@pytest.mark.parametrize('methodtype', ['hc', 'tabu', 'ex'])
def test_bge_finds_the_network(methodtype):
    model = bn.structure_learning.fit(_gaussian(), methodtype=methodtype, scoretype='bge')
    assert bn.shd(_adjmat([('a', 'b'), ('b', 'd'), ('c', 'd')], list('abcd')), model) == 0
    assert set(model['structure_scores']) == {'loglik-g', 'aic-g', 'bic-g'}


def test_bge_wrong_parameters():
    with pytest.raises(ValueError, match='iss_w > 5'):
        BGe(_gaussian(), iss_w=5)


# %% ebic-cg
def test_ebic_cg():
    df = _gaussian()
    df['g'] = np.where(df['a'] > 3, 'x', 'y')
    bic, _ = SetScoringType(df, 'bic-cg')
    ebic, _ = SetScoringType(df, 'ebic-cg')
    for node, parents in (('d', ()), ('d', ('g', 'b')), ('g', ('a',))):
        assert ebic.local_score(node, parents) == pytest.approx(bic.local_score(node, parents) - 0.5 * len(parents) * np.log(5))
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='ebic-cg')
    assert set(model['structure_scores']) == {'bic-cg', 'aic-cg', 'loglik-cg'}
    assert bn.structure_scores(model, df, scoring_method='ebic-cg')['ebic-cg'] < model['structure_scores']['bic-cg']


# %% Random restarts
def _local_optimum():
    """Data of a discrete network with 12 nodes, for which hill climbing does not find the best network."""
    rng = np.random.default_rng(24)
    n, values = 500, {}
    for i in range(12):
        parents = [f'n{k}' for k in rng.choice(i, size=min(i, rng.integers(0, 4)), replace=False)] if i else []
        config = sum((values[p] * 3 ** k for k, p in enumerate(parents)), np.zeros(n, dtype=int))
        table = rng.dirichlet([0.3] * 3, size=27)
        values[f'n{i}'] = (rng.random(n)[:, None] > np.cumsum(table[config], axis=1)).sum(axis=1).clip(0, 2)
    return pd.DataFrame(values)


def test_restart_improves_the_score_and_is_reproducible():
    df = _local_optimum()
    base = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
    one = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic', restart=8, seed=1)
    two = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic', restart=8, seed=1)
    assert one['structure_scores']['bic'] > base['structure_scores']['bic']
    assert one['model_edges'] == two['model_edges']
    assert bn.structure_learning.fit(df, methodtype='hc', scoretype='bic', restart=0)['model_edges'] == base['model_edges']


def test_restart_respects_the_constraints():
    df = _local_optimum()
    nodes = list(df.columns)
    black_list = bn.tiers2blacklist([nodes[:6], nodes[6:]])
    fixed = [('n0', 'n11')]
    for methodtype in ('hc', 'tabu', 'mmhc'):
        kwargs = {} if methodtype == 'mmhc' else {'fixed_edges': fixed}
        model = bn.structure_learning.fit(df, methodtype=methodtype, scoretype='bic', restart=3, seed=0, black_list=black_list, bw_list_method='edges', max_indegree=2, tabu_length=10, **kwargs)
        assert not set(model['model_edges']) & set(black_list)
        assert model['adjmat'].sum(axis=0).max() <= 2
        assert nx.is_directed_acyclic_graph(model['model'])
        if kwargs: assert fixed[0] in model['model_edges']
    white_list = [('n0', 'n1'), ('n1', 'n2'), ('n2', 'n0'), ('n3', 'n4')]
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='aic', restart=3, seed=0, white_list=white_list, bw_list_method='edges')
    assert set(model['model_edges']) <= set(white_list)


def test_restart_not_supported():
    with pytest.raises(ValueError, match='"restart" does not work'):
        bn.structure_learning.fit(_local_optimum(), methodtype='pc', restart=2)


# %% Discretization
def test_quantile_and_interval():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'x': rng.exponential(size=1000), 'y': rng.normal(size=1000) * 1e-9, 'k': rng.integers(0, 3, 1000)})
    df.loc[5, 'x'] = np.nan
    before = df.copy()
    q = bn.discretize(df, method='quantile', bins=4)
    w = bn.discretize(df, method='interval', bins={'x': 5})
    pd.testing.assert_frame_equal(df, before)
    assert q['x'].value_counts().max() - q['x'].value_counts().min() <= 2
    assert q['y'].nunique() == 4 and w['x'].cat.categories.size == 5 and w['y'].cat.categories.size == 3
    assert np.ptp([i.length for i in w['x'].cat.categories[1:]]) < 1e-9
    assert q['k'].equals(df['k'])
    for out in (q, w):
        assert out['x'].isna().sum() == 1
        for col in ('x', 'y'):
            assert all(v in i for v, i in zip(df[col], out[col]) if not pd.isna(v))
    # The same intervals as pandas
    assert (q['y'].cat.codes == pd.qcut(df['y'], 4, labels=False)).all()
    assert (w['y'].cat.codes == pd.cut(df['y'], 3, labels=False)).all()


def _mutual_information(a, b):
    table = pd.crosstab(a, b).to_numpy() / len(a)
    outer = np.outer(table.sum(axis=1), table.sum(axis=0))
    return np.sum(table[table > 0] * np.log(table[table > 0] / outer[table > 0]))


def test_hartemink_joins_the_intervals_with_the_smallest_loss():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 2000)
    # y changes at 2 and 3 only: the breaks should be there, and not at the quantiles 3.3 and 6.7
    y = np.select([x < 2, x < 3], [0, 5], 10) + rng.normal(0, 1, 2000)
    df = pd.DataFrame({'x': x, 'y': y, 'noise': rng.choice(['a', 'b'], 2000)})
    out = bn.discretize(df, method='hartemink', bins=3, initial_bins=20)
    breaks = [i.right for i in out['x'].cat.categories]
    assert breaks[0] == pytest.approx(2, abs=0.15) and breaks[1] == pytest.approx(3, abs=0.15)
    quantile = bn.discretize(df, method='quantile', bins=3)
    assert _mutual_information(out['x'].cat.codes, out['y'].cat.codes) > _mutual_information(quantile['x'].cat.codes, quantile['y'].cat.codes)

    # One step, compared with computing the mutual information for every possible join
    start = bn.discretize(df, method='quantile', bins=6)
    codes, y_codes = start['x'].cat.codes.to_numpy(), start['y'].cat.codes
    values = [_mutual_information(np.where(codes > i, codes - 1, codes), y_codes) + _mutual_information(np.where(codes > i, codes - 1, codes), df['noise']) for i in range(5)]
    step = bn.discretize(df, method='hartemink', bins={'x': 5, 'y': 6}, initial_bins=6)
    best = int(np.argmax(values))
    assert (step['x'].cat.codes == np.where(codes > best, codes - 1, codes)).all()


def test_discretized_data_can_be_used_for_learning():
    df = bn.discretize(_gaussian(1000), method='hartemink')
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
    assert {frozenset(e) for e in model['model_edges']} >= {frozenset('ab'), frozenset('bd')}
    model = bn.parameter_learning.fit(model, df)
    value = bn.discretize_value(df['a'], 3.0)
    assert bn.inference.fit(model, variables=['b'], evidence={'a': value}).df['p'].sum() == pytest.approx(1)


def test_discretize_errors():
    df = _gaussian()
    with pytest.raises(ValueError, match='is unknown'): bn.discretize(df, method='other')
    with pytest.raises(ValueError, match='requires edges'): bn.discretize(df)
    with pytest.raises(ValueError, match='bins must be'): bn.discretize(df, method='quantile', bins=1)
    with pytest.raises(ValueError, match='constant'): bn.discretize(df.assign(a=1.0), method='interval')


# %% dedup
def test_dedup():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    df = pd.DataFrame({'k': rng.integers(0, 2, 500), 'x': x, 'neg': -x * 1000 + rng.normal(size=500), 'free': rng.normal(size=500), 'copy': x})
    df['k2'] = df['k']  # discrete columns are not compared
    df.loc[:10, 'copy'] = np.nan
    assert list(bn.dedup(df).columns) == ['k', 'x', 'free', 'k2']
    assert list(bn.dedup(df[['copy', 'neg', 'x']]).columns) == ['copy']
    with pytest.raises(ValueError): bn.dedup(df, threshold=0)


# %% SID
def _sid_from_effects(true, learned, nodes, seed):
    """SID by comparing the real effect of every intervention with the effect after adjustment, in a random linear Gaussian model."""
    p = len(nodes)
    rng = np.random.default_rng(seed)
    B = _adjmat(true, nodes).to_numpy().T * rng.uniform(0.5, 2, (p, p)) * rng.choice([-1, 1], (p, p))
    noise = np.diag(rng.uniform(0.5, 2, p))
    def covariance(B, noise):
        A = np.linalg.inv(np.eye(p) - B)
        return A @ noise @ A.T
    S = covariance(B, noise)
    distance = 0
    for x in range(p):
        z = [nodes.index(i) for i, j in learned if j == nodes[x]]
        B_do, noise_do = B.copy(), noise.copy()
        B_do[x], noise_do[x] = 0, 0
        total = np.linalg.inv(np.eye(p) - B_do)
        S_do = covariance(B_do, noise_do)
        for y in range(p):
            if x == y: continue
            real = total[y, x], S_do[y, y]
            if y in z:
                adjusted = 0, S[y, y]
            else:
                idx = [x, *z]
                beta = np.linalg.solve(S[np.ix_(idx, idx)], S[idx, y])
                residual = S[y, y] - beta @ S[idx, y]
                adjusted = beta[0], residual + beta[1:] @ S[np.ix_(z, z)] @ beta[1:]
            distance += not np.allclose(real, adjusted, atol=1e-8)
    return distance


def test_sid_equals_the_number_of_wrong_effects():
    nodes = list('ABCDE')
    rng = np.random.default_rng(0)
    def random_dag():
        order = rng.permutation(nodes)
        return [(str(i), str(j)) for i, j in itertools.combinations(order, 2) if rng.random() < 0.45]
    for seed in range(150):
        true, learned = random_dag(), random_dag()
        assert bn.sid(_adjmat(true, nodes), _adjmat(learned, nodes[::-1])) == _sid_from_effects(true, learned, nodes, seed), (true, learned)


def test_sid_known_cases():
    true = bn.make_DAG([('A', 'B'), ('B', 'C')])
    assert bn.sid(true, true) == 0
    # An extra edge that agrees with the order of the variables does no harm, a missing or reversed edge does
    assert bn.sid(true, bn.make_DAG([('A', 'B'), ('B', 'C'), ('A', 'C')])) == 0
    assert bn.sid(true, bn.make_DAG([('B', 'A'), ('B', 'C')])) == 3
    with pytest.raises(ValueError, match='same variables'): bn.sid(true, bn.make_DAG([('A', 'B')]))
    with pytest.raises(ValueError, match='must be a DAG'): bn.sid(true, bn.cpdag(true))
