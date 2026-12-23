"""Tests for parameters of continuous and mixed networks that are set by hand: bn.make_DAG(edges, CPD={...})."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest
from pgmpy.factors.discrete import TabularCPD

import bnlearn as bn

EDGES = [('smoker', 'pressure'), ('age', 'pressure'), ('pressure', 'ill'), ('smoker', 'ill'), ('ill', 'days')]


def _params():
    pressure = {'no': {'intercept': 90, 'coef': {'age': 0.6}, 'std': 8}, 'yes': {'intercept': 95, 'coef': {'age': 0.8}, 'std': 10}}
    ill = {s: {'intercept': {'yes': b, 'no': 0}, 'coef': {'pressure': {'yes': 0.1, 'no': 0}}} for s, b in (('no', -13), ('yes', -12))}
    return {'smoker': TabularCPD('smoker', 2, [[0.7], [0.3]], state_names={'smoker': ['no', 'yes']}),
            'age': {'intercept': 50, 'std': 10}, 'pressure': pressure, 'ill': ill,
            'days': {'yes': {'intercept': 10, 'std': 2}, 'no': {'intercept': 1, 'std': 0.5}}}


def test_mixed_parameters_are_recovered_from_samples():
    model = bn.make_DAG(EDGES, CPD=_params())
    df = bn.sampling(model, n=40000, seed=1)
    assert list(model['adjmat'].columns) and set(df.columns) == set(_params())
    fitted = bn.parameter_learning.fit(bn.make_DAG(EDGES), df)
    found = {c['variable']: c for c in fitted['continuous_cpds']}
    for name in ('pressure', 'days', 'age'):
        true = next(c for c in model['continuous_cpds'] if c['variable'] == name)
        assert true['disc_parents'] == found[name]['disc_parents'] and true['cont_parents'] == found[name]['cont_parents']
        assert set(true['configs']) == set(found[name]['configs'])
        for key, cfg in true['configs'].items():
            np.testing.assert_allclose(found[name]['configs'][key]['std'], cfg['std'], rtol=0.03)
            np.testing.assert_allclose(found[name]['configs'][key]['beta'], cfg['beta'], rtol=0.05)
    # The softmax parameters are only known up to a constant, so compare the probabilities
    logit = 0.1 * df['pressure'] - np.where(df['smoker'] == 'yes', 12, 13)
    assert abs((1 / (1 + np.exp(-logit))).mean() - (df['ill'] == 'yes').mean()) < 0.01


def test_mixed_model_works_with_the_other_functions(tmp_path):
    model = bn.make_DAG(EDGES, CPD=_params())
    q = bn.inference.fit(model, variables=['smoker'], evidence={'days': 9.5}, seed=1, verbose=0)
    assert q.df.set_index('smoker')['p']['yes'] > 0.3
    q = bn.inference.fit(model, variables=['pressure'], do={'smoker': 'yes', 'age': 60}, seed=1, verbose=0)
    assert abs(q.means['pressure'] - (95 + 0.8 * 60)) < 0.5
    df = bn.sampling(model, n=300, seed=2)
    assert (bn.predict(model, df, variables=['ill'], verbose=0)['ill'].values == df['ill'].values).mean() > 0.9
    gaps = df.copy()
    gaps.loc[:20, 'ill'] = None
    imputed = bn.impute.network(gaps, model)
    assert (imputed['ill'][:21] == df['ill'][:21]).mean() > 0.9
    assert set(bn.print_CPD(model)) == {'smoker'}
    bn.plot(model, params_static={'visible': False})
    bn.save(model, filepath=str(tmp_path / 'm.pkl'), overwrite=True)
    assert len(bn.load(filepath=str(tmp_path / 'm.pkl'))['model_edges']) == 5


def test_interactive_plot(tmp_path):
    pytest.importorskip('d3blocks')
    bn.plot(bn.make_DAG(EDGES, CPD=_params()), output='interactive', params_interactive={'filepath': str(tmp_path / 'p.html'), 'showfig': False})


def test_continuous_network_gives_the_exact_answer():
    model = bn.make_DAG([('a', 'b'), ('b', 'c')], CPD={'a': {'intercept': 1, 'std': 2}, 'b': {'intercept': 0, 'coef': {'a': 3}, 'std': 1}, 'c': {'intercept': -1, 'coef': {'b': 0.5}, 'std': 1}})
    assert bn.utils.model_kind(model) == 'linear-gaussian'
    q = bn.inference.fit(model, variables=['c'], evidence={'a': 2}, verbose=0)
    assert np.isclose(q.means['c'], 2) and np.isclose(q.stds['c'], np.sqrt(1.25))


def test_tuple_keys_follow_the_order_of_the_edges():
    cpd = {n: TabularCPD(n, 2, [[0.5], [0.5]], state_names={n: s}) for n, s in (('x', ['a', 'b']), ('y', [0, 1]))}
    values = {(a, b): {'intercept': 10 * (a == 'b') + b, 'std': 0.01} for a in 'ab' for b in (0, 1)}
    model = bn.make_DAG([('x', 'z'), ('y', 'z')], CPD={**cpd, 'z': values})
    df = bn.sampling(model, n=200, seed=1)
    np.testing.assert_allclose(df['z'], 10 * (df['x'] == 'b') + df['y'].astype(int), atol=0.1)


def test_existing_dag_isolated_nodes_and_dict_of_tables():
    params = {'a': {'intercept': 0, 'std': 1}, 'b': {'intercept': 0, 'coef': {'a': 1}, 'std': 1}, 'z': {'intercept': 5, 'std': 1}}
    for dag in (bn.make_DAG([('a', 'b'), 'z']), [('a', 'b'), 'z']):
        assert set(bn.make_DAG(dag, CPD=params)['adjmat'].columns) == {'a', 'b', 'z'}
    tables = {c.variable: c for c in bn.build_cpts_from_structure([('a', 'b')], variable_card=2)}
    assert len(bn.make_DAG([('a', 'b')], CPD=tables)['model'].get_cpds()) == 2


@pytest.mark.parametrize('node, value, message', [
    ('age', None, 'needs parameters'),
    ('age', {'intercept': 50, 'std': 0}, 'larger than 0'),
    ('age', {'intercept': 50}, 'keys'),
    ('age', {'intercept': 50, 'std': 1, 'coef': {'smoker': 1}}, 'one coefficient'),
    ('age', {'std': 1}, 'intercept'),
    ('pressure', {'intercept': 90, 'coef': {'age': 0.6}, 'std': 8}, 'each combination'),
    ('days', {'yes': {'intercept': 10, 'std': 2}}, 'Missing'),
    ('ill', TabularCPD('ill', 2, [[0.5], [0.5]], state_names={'ill': ['yes', 'no']}), 'has parents'),
    ('smoker', TabularCPD('other', 2, [[0.5], [0.5]]), 'is for variable'),
])
def test_wrong_parameters(node, value, message):
    params = _params()
    if value is None: params.pop(node)
    else: params[node] = value
    with pytest.raises(ValueError, match=message):
        bn.make_DAG(EDGES, CPD=params)
