"""Tests for parameter learning of Dynamic Bayesian Networks."""
import numpy as np
import pandas as pd
import pytest
from pgmpy.models import DynamicBayesianNetwork

import bnlearn as bn

EDGES = [(('A', 0), ('B', 0)), (('A', 0), ('A', 1))]


def _sequences(stay, n=1000, slices=4, seed=0):
    """A keeps its state with probability [stay], and B is a noisy copy of A."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n)
    data = {}
    for t in range(slices):
        if t > 0:
            a = np.where(rng.random(n) < stay, a, 1 - a)
        data[('A', t)] = a
        data[('B', t)] = np.where(rng.random(n) < .8, a, 1 - a)
    return pd.DataFrame(data)


def _tables(model):
    return {tuple(cpd.variable): cpd.get_values() for cpd in model.get_cpds()}


def _assert_equal(tables, expected):
    assert tables.keys() == expected.keys()
    for node in expected:
        np.testing.assert_allclose(tables[node], expected[node])


@pytest.mark.parametrize('slices', [2, 4])
@pytest.mark.parametrize('edges', [EDGES, [('A', 'B')]])
def test_dbn_matches_pgmpy(edges, slices):
    df = _sequences(.9, slices=slices)
    model = bn.parameter_learning.fit(bn.make_DAG(edges, methodtype='DBN'), df)
    expected = DynamicBayesianNetwork(EDGES if edges is EDGES else EDGES[:1])
    expected.fit(df)
    _assert_equal(_tables(model['model']), _tables(expected))
    assert len(model['model'].cpds) == 4


def test_dbn_learns_from_the_data():
    DAG = bn.make_DAG(EDGES, methodtype='DBN')
    for stay in (.9, .2):
        tables = _tables(bn.parameter_learning.fit(DAG, _sequences(stay))['model'])
        np.testing.assert_allclose(tables[('A', 1)], [[stay, 1 - stay], [1 - stay, stay]], atol=.05)
        for t in (0, 1):
            np.testing.assert_allclose(tables[('B', t)], [[.8, .2], [.2, .8]], atol=.05)


def test_dbn_refit_and_extra_columns():
    df = _sequences(.9)
    model = bn.parameter_learning.fit(bn.make_DAG(EDGES, methodtype='DBN'), _sequences(.2))
    model = bn.parameter_learning.fit(model, df.assign(id=1))
    expected = DynamicBayesianNetwork(EDGES)
    expected.fit(df)
    _assert_equal(_tables(model['model']), _tables(expected))


@pytest.mark.parametrize('df', [pd.DataFrame({'A': [0, 1], 'B': [1, 0]}), _sequences(.9, slices=1)])
def test_dbn_requires_two_time_slices(df):
    with pytest.raises(ValueError, match='two time slices'):
        bn.parameter_learning.fit(bn.make_DAG(EDGES, methodtype='DBN'), df)
