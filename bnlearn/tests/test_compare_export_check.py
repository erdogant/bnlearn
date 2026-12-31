"""Tests for compare, cpdag, shd, export_model and check_parameters."""
import itertools
import logging

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.readwrite import BIFReader, NETReader

import bnlearn as bn


def _adjmat(edges, nodes):
    adjmat = pd.DataFrame(False, index=nodes, columns=nodes)
    for i, j in edges: adjmat.loc[i, j] = True
    return adjmat


def _all_dags(nodes):
    pairs = list(itertools.combinations(nodes, 2))
    for choice in itertools.product([0, 1, 2], repeat=len(pairs)):
        edges = [(i, j) if c == 1 else (j, i) for c, (i, j) in zip(choice, pairs) if c > 0]
        graph = nx.DiGraph(edges)
        if nx.is_directed_acyclic_graph(graph): yield edges


def _skeleton_and_v_structures(edges):
    """Two networks are equivalent if and only if these are the same (Verma and Pearl)."""
    skeleton = {frozenset(e) for e in edges}
    v_structures = {(frozenset((i, k)), j) for i, j in edges for k, l in edges if l == j and i != k and frozenset((i, k)) not in skeleton}
    return frozenset(skeleton), frozenset(v_structures)


# %% Compare
def test_compare_counts_negative_edges():
    nodes = list('ABCD')
    true = pd.DataFrame([[0, -2, -1, 1], [0, 0, -0.5, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                        index=nodes, columns=nodes)
    pred = pd.DataFrame([[0, -3, 1, -1], [0, 0, np.nan, -0.5], [0, 0, 0, 0], [0, 0, 0, 0]],
                        index=nodes, columns=nodes)
    expected = pd.DataFrame([[0, 1, 1, 1], [0, 0, -1, 2], [0, 0, 0, 0], [0, 0, 0, 0]],
                            index=nodes, columns=nodes)

    scores, diff = bn.compare({'adjmat': true}, {'adjmat': pred}, showfig=False, confusion_matrix=False)
    pd.testing.assert_frame_equal(diff, expected)
    np.testing.assert_array_equal(scores, [[11, 1], [1, 3]])


# %% CPDAG
def test_cpdag_is_the_union_of_all_equivalent_networks():
    nodes = list('ABCD')
    classes = {}
    for edges in _all_dags(nodes):
        classes.setdefault(_skeleton_and_v_structures(edges), []).append(edges)
    assert sum(map(len, classes.values())) == 543  # known number of DAGs with 4 nodes
    assert len(classes) == 185                     # known number of equivalence classes
    for members in classes.values():
        expected = _adjmat({e for edges in members for e in edges}, nodes)
        for edges in members:
            out = bn.cpdag(_adjmat(edges, nodes))
            assert out['adjmat'].equals(expected)
            assert sorted(out['directed_edges'] + out['undirected_edges']) == sorted(edges)
            assert all(not expected.loc[j, i] for i, j in out['directed_edges'])


def test_cpdag_does_not_change_the_input_and_handles_weights():
    model = bn.make_DAG([('A', 'B'), ('B', 'C')])
    before = model['adjmat'].copy()
    assert bn.cpdag(model)['directed_edges'] == []
    assert model['adjmat'].equals(before)
    weights = pd.DataFrame([[0, 0, -2.0], [0, 0, 0.5], [0, 0, 0]], index=list('ABC'), columns=list('ABC'))
    assert bn.cpdag(weights)['directed_edges'] == [('A', 'C'), ('B', 'C')]


def test_cpdag_rejects_a_cycle():
    with pytest.raises(ValueError, match='must be a DAG'):
        bn.cpdag(_adjmat([('A', 'B'), ('B', 'C'), ('C', 'A')], list('ABC')))


# %% SHD
def test_shd_matches_pgmpy_on_dags():
    from pgmpy.base import DAG
    from pgmpy.metrics import SHD
    dags = list(_all_dags(list('ABCD')))
    rng = np.random.default_rng(0)
    for _ in range(200):
        e1, e2 = dags[rng.integers(len(dags))], dags[rng.integers(len(dags))]
        d1, d2 = DAG(), DAG()
        for d, e in ((d1, e1), (d2, e2)):
            d.add_nodes_from('ABCD')
            d.add_edges_from(e)
        a1, a2 = _adjmat(e1, list('ABCD')), _adjmat(e2, list('DBCA'))  # other order of the columns
        assert bn.shd(a1, a2, cpdag=False) == SHD()(true_causal_graph=d1, est_causal_graph=d2) == bn.shd(a2, a1, cpdag=False)
        assert (bn.shd(a1, a2) == 0) == (_skeleton_and_v_structures(e1) == _skeleton_and_v_structures(e2))


def test_shd_counts():
    true = bn.make_DAG([('A', 'C'), ('B', 'C'), ('C', 'D')])
    assert bn.shd(true, true) == 0
    other = _adjmat([('A', 'C'), ('C', 'B')], list('ABCD'))  # B-C reversed and C-D missing
    assert bn.shd(true, other, cpdag=False) == 2
    # Equivalence classes: A->C<-B, C->D against A-C-B. All three connections differ.
    assert bn.shd(true, other) == 3
    # The output of cpdag can be used as input
    assert bn.shd(bn.cpdag(true), true) == 0


def test_shd_requires_the_same_variables():
    with pytest.raises(ValueError, match=r"Only in one of them: \['C'\]"):
        bn.shd(bn.make_DAG([('A', 'B')]), bn.make_DAG([('A', 'B'), ('B', 'C')]))


# %% Precision and recall of the edges
def test_edge_metrics():
    true = bn.make_DAG([('A', 'B'), ('B', 'C'), ('C', 'D'), ('A', 'D')])
    assert bn.edge_metrics(true, true) == {'edges': 4, 'precision': 1, 'recall': 1, 'f1': 1, 'direction_recall': 1}
    # A->B correct, B-C reversed, A->C extra, C->D and A->D missing. Other order of the columns.
    other = _adjmat([('A', 'B'), ('C', 'B'), ('A', 'C')], list('DBCA'))
    out = bn.edge_metrics(true, other)
    assert out['edges'] == 3
    assert np.allclose([out['precision'], out['recall'], out['f1'], out['direction_recall']], [2 / 3, 2 / 4, 4 / 7, 1 / 4])
    # An edge without direction is found, but its direction is not
    undirected = bn.edge_metrics(_adjmat([('A', 'B')], list('AB')), _adjmat([('A', 'B'), ('B', 'A')], list('AB')))
    assert undirected == {'edges': 1, 'precision': 1, 'recall': 1, 'f1': 1, 'direction_recall': 0}


def test_edge_metrics_empty_and_different_variables():
    true, empty = _adjmat([('A', 'B')], list('AB')), _adjmat([], list('AB'))
    assert set(bn.edge_metrics(true, empty).values()) == {0}
    assert set(bn.edge_metrics(empty, true).values()) == {0, 1}
    with pytest.raises(ValueError, match=r"Only in one of them: \['C'\]"):
        bn.edge_metrics(true, _adjmat([('A', 'B')], list('ABC')))


# %% BIF and NET
def _read(path):
    return (BIFReader if path.endswith('.bif') else NETReader)(path).get_model()


@pytest.mark.parametrize('extension', ['bif', 'net'])
def test_export_keeps_structure_names_and_probabilities(tmp_path, extension):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({'a': rng.choice(['x', 'y', 'z'], 300), 'b': rng.integers(0, 2, 300)})
    df['c'] = [f'{a}{(b + rng.integers(0, 3)) % 3}' for a, b in zip(df['a'], df['b'])]
    df['alone'] = rng.choice(['no', 'yes'], 300, p=[0.99, 0.01])
    model = bn.make_DAG([('a', 'c'), ('b', 'c')], isolated_nodes=['alone'])
    model = bn.parameter_learning.fit(model, df, methodtype='ml')
    path = bn.export_model(model, str(tmp_path / f'model.{extension}'))
    out = _read(path)
    assert set(out.nodes()) == set(model['model'].nodes())
    assert set(out.edges()) == set(model['model'].edges())
    for cpd in model['model'].get_cpds():
        new = out.get_cpds(cpd.variable)
        assert new.variables == cpd.variables
        assert new.state_names == {k: [str(s) for s in v] for k, v in cpd.state_names.items()}
        np.testing.assert_allclose(new.values, cpd.values, rtol=1e-14)


@pytest.mark.parametrize('extension', ['bif', 'net'])
def test_export_small_probabilities_and_invalid_names(tmp_path, extension, caplog):
    states = [pd.Interval(0.0, 1.5), pd.Interval(1.5, 3.0)]
    dag = DiscreteBayesianNetwork([('my var', 'y')])
    dag.add_cpds(TabularCPD('my var', 2, [[1e-9], [1 - 1e-9]], state_names={'my var': states}),
                 TabularCPD('y', 2, [[1 / 3, 1], [2 / 3, 0]], ['my var'], [2], state_names={'y': ['<5', '>=5'], 'my var': states}))
    model = {'model': dag, 'adjmat': bn.dag2adjmat(dag)}
    logger = bn.get_logger()
    logger.setLevel(logging.WARNING)
    logger.addHandler(caplog.handler)
    try:
        out = _read(bn.export_model(model, str(tmp_path / f'm.{extension}')))
    finally:
        logger.removeHandler(caplog.handler)
    assert 'my_var' in caplog.text
    assert out.get_cpds('my_var').state_names['my_var'] == ['0.0_1.5', '1.5_3.0']
    assert out.get_cpds('y').state_names['y'] == ['<5', '>=5']
    np.testing.assert_array_equal(out.get_cpds('my_var').values, [1e-9, 1 - 1e-9])
    np.testing.assert_array_equal(out.get_cpds('y').values, [[1 / 3, 1], [2 / 3, 0]])
    assert list(dag.nodes()) == ['my var', 'y']  # the model is not changed


def test_exported_bif_can_be_loaded_with_fetch(tmp_path):
    model = bn.fetch('sprinkler')
    path = bn.export_model(model, str(tmp_path / 'sprinkler.bif'))
    loaded = bn.fetch(path)
    assert bn.shd(model, loaded, cpdag=False) == 0
    evidence = {'Rain': 1, 'Sprinkler': 0}
    q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence=evidence)
    q2 = bn.inference.fit(loaded, variables=['Wet_Grass'], evidence=evidence)
    np.testing.assert_allclose(q1.values, q2.values)


def test_export_errors(tmp_path):
    model = bn.fetch('sprinkler')
    path = str(tmp_path / 'a.bif')
    bn.export_model(model, path)
    with pytest.raises(FileExistsError):
        bn.export_model(model, path)
    bn.export_model(model, path, overwrite=True)
    with pytest.raises(ValueError, match='must end with'):
        bn.export_model(model, str(tmp_path / 'a.txt'))
    with pytest.raises(ValueError, match='probability tables'):
        bn.export_model(bn.structure_learning.fit(bn.sampling(model, n=100), methodtype='hc'), str(tmp_path / 'b.bif'))
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 2)), columns=['A', 'B'])
    with pytest.raises(ValueError, match='Only discrete networks'):
        bn.export_model(bn.parameter_learning.fit(bn.make_DAG([('A', 'B')]), df), str(tmp_path / 'b.bif'))
    dag = DiscreteBayesianNetwork()
    dag.add_node('a')
    dag.add_cpds(TabularCPD('a', 2, [[0.5], [0.5]], state_names={'a': ['x y', 'x,y']}))
    with pytest.raises(ValueError, match='not unique'):
        bn.export_model({'model': dag, 'adjmat': bn.dag2adjmat(dag)}, str(tmp_path / 'c.bif'))


# %% check_parameters
def _row(out, node):
    return out.set_index('node').loc[node]


def test_check_parameters_discrete():
    df = pd.DataFrame({'a': [0, 0, 0, 1, 1, 2], 'b': [0, 1, 1, 0, 0, 1], 'y': ['p', 'p', 'q', 'q', 'q', 'p']})
    model = bn.make_DAG([('a', 'y'), ('b', 'y')])
    out = bn.check_parameters(model, df)
    y = _row(out, 'y')
    # (1, 1) and (2, 0) never occur; (0, 0), (1, 0) and (2, 1) have a single state
    assert (y['configurations'], y['unobserved'], y['min_rows'], y['singular'], y['identifiable']) == (6, 2, 0, 3, False)
    a = _row(out, 'a')
    assert (a['configurations'], a['unobserved'], a['min_rows'], a['singular'], a['identifiable']) == (1, 0, 6, 0, True)
    # The unobserved configurations are the ones for which maximum likelihood returns equal probabilities
    fitted = bn.parameter_learning.fit(model, df, methodtype='ml')
    values = fitted['model'].get_cpds('y').get_values()
    assert (np.isclose(values[0], 0.5) & np.isclose(values[1], 0.5)).sum() == y['unobserved'] + 1  # (0, 1) is really 50/50


def test_check_parameters_continuous():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'x1': rng.normal(size=60) * 1e6, 'x2': rng.normal(size=60) * 1e-6})
    df['x3'] = df['x1'] * 2e-6 - df['x2'] * 1e6
    df['y'] = df['x2'] * 1e6 + rng.normal(size=60)
    df['exact'] = 5 + 3 * df['x1']
    ok = _row(bn.check_parameters(bn.make_DAG([('x1', 'y'), ('x2', 'y'), ('x1', 'exact')]), df.drop(columns='x3')), 'y')
    assert ok['identifiable'] and ok['singular'] == 0
    out = bn.check_parameters(bn.make_DAG([('x1', 'y'), ('x2', 'y'), ('x3', 'y'), ('x1', 'exact')]), df)
    assert _row(out, 'y')['not_unique'] == 1 and not _row(out, 'y')['identifiable']
    assert _row(out, 'exact')['singular'] == 1 and _row(out, 'exact')['identifiable']
    # Two rows can not determine an intercept and two coefficients
    assert not _row(bn.check_parameters(bn.make_DAG([('x1', 'y'), ('x2', 'y')]), df.iloc[:2]), 'y')['identifiable']


def test_check_parameters_mixed():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'g': ['a'] * 40 + ['b'] * 2 + ['c'] * 30, 'h': ['u', 'v'] * 20 + ['u'] * 32, 'x': rng.normal(size=72)})
    df['y'] = df['x'] + rng.normal(size=72)
    y = _row(bn.check_parameters(bn.make_DAG([('g', 'y'), ('h', 'y'), ('x', 'y')]), df), 'y')
    assert (y['configurations'], y['unobserved'], y['not_unique']) == (6, 2, 0)
    assert y['singular'] == 1  # a line through the two rows of b
    y = _row(bn.check_parameters(bn.make_DAG([('g', 'y'), ('x', 'y')]), df.drop(index=[40])), 'y')
    assert (y['unobserved'], y['not_unique'], y['min_rows']) == (0, 1, 1)


def test_check_parameters_ignores_rows_with_missing_values():
    df = pd.DataFrame({'a': ['x', 'x', 'y', 'y'], 'b': ['p', 'q', None, None]})
    b = _row(bn.check_parameters(bn.make_DAG([('a', 'b')]), df), 'b')
    assert (b['unobserved'], b['configurations']) == (1, 2)


def test_parameter_learning_warns(caplog):
    df = pd.DataFrame({'a': [0, 0, 1, 1] * 10, 'b': [0, 1, 0, 0] * 10, 'y': [0, 1, 1, 0] * 10})
    logger = bn.get_logger()
    logger.setLevel(logging.WARNING)
    logger.addHandler(caplog.handler)
    try:
        bn.parameter_learning.fit(bn.make_DAG([('a', 'y')]), df[['a', 'y']], methodtype='bayes')
        assert 'enough information' not in caplog.text
        bn.parameter_learning.fit(bn.make_DAG([('a', 'y'), ('b', 'y')]), df, methodtype='bayes')
        assert '1 of 3 nodes' in caplog.text and 'y (1 of 4)' in caplog.text
        caplog.clear()
        bn.parameter_learning.fit(bn.make_DAG([('a', 'y'), ('b', 'y')]), df, methodtype='bayes', verbose=0)
        assert caplog.text == ''
    finally:
        logger.removeHandler(caplog.handler)
