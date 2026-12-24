import warnings

import bnlearn as bn
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests

from pgmpy.estimators import TreeSearch
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination
from pgmpy.structure_score import BaseStructureScore

@pytest.fixture
def sprinkler():
    return bn.fetch(as_dataframe=True)


@pytest.fixture
def asia_sampling():
    asia_dag = bn.fetch('sprinkler')
    return bn.sampling(asia_dag, n=1000)


def test_default_method(sprinkler):
    model = bn.structure_learning.fit(sprinkler)
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_hc(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='hc', scoretype='bic')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_hc_bic(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='hc', scoretype='bic')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_hc_k2(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='hc', scoretype='k2')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_cs_bdeu(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='cs', scoretype='bdeu')
    assert model.keys() == {'undirected', 'undirected_edges', 'pdag', 'pdag_edges', 'dag', 'dag_edges', 'model',
                            'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_cs_k2(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='cs', scoretype='k2')
    assert model.keys() == {'undirected', 'undirected_edges', 'pdag', 'pdag_edges', 'dag', 'dag_edges', 'model',
                            'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_ex_bdeu(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='ex', scoretype='bdeu')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_ex_k2(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='ex', scoretype='k2')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_cl(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='cl', root_node='Cloudy')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_tan(sprinkler):
    model = bn.structure_learning.fit(sprinkler, methodtype='tan', root_node='Cloudy', class_node='Rain')
    assert model.keys() == {'model', 'model_edges', 'adjmat', 'config', 'structure_scores'}


def test_filtering_no_filter(asia_sampling):
    model = bn.structure_learning.fit(asia_sampling)
    # assert set(model['adjmat'].columns.values) == {'smoke', 'bronc', 'lung', 'asia', 'tub', 'either', 'dysp', 'xray'}
    assert set(model['adjmat'].columns.values) == {'Cloudy', 'Sprinkler', 'Rain', 'Wet_Grass'}


# def test_hc_white_list_nodes(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='hc', white_list=['smoke', 'either'], bw_list_method='nodes')
#     assert set(model['adjmat'].columns) == {'smoke', 'either'}


# def test_hc_white_list_edges(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='hc', white_list=['smoke', 'either'], bw_list_method='edges')
#     assert set(model['adjmat'].columns) == {'smoke', 'bronc', 'lung', 'asia', 'tub', 'either', 'dysp', 'xray'}


# def test_hc_black_list_nodes(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='hc', black_list=['smoke', 'either'], bw_list_method='nodes')
#     assert set(model['adjmat'].columns) == {'bronc', 'lung', 'asia', 'tub', 'dysp', 'xray'}


# def test_hc_black_list_edges(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='hc', scoretype='bic', black_list=['smoke', 'either'], bw_list_method='edges')
    # assert set(model['adjmat'].columns) == {'smoke', 'bronc', 'lung', 'asia', 'tub', 'either', 'dysp', 'xray'}


# def test_ex_white_list_nodes(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='ex', white_list=['smoke', 'either'], bw_list_method='nodes')
#     assert set(model['adjmat'].columns) == {'either', 'smoke'}


# def test_ex_black_list_nodes(asia_sampling):
#     model = bn.structure_learning.fit(asia_sampling, methodtype='ex', black_list=['asia', 'tub', 'either', 'dysp', 'xray'], bw_list_method='nodes')
#     assert set(model['adjmat'].columns) == {'bronc', 'lung', 'smoke'}


# def test_filtering(asia_sampling):
#     # cs filter
#     model = bn.structure_learning.fit(asia_sampling, methodtype='cs', white_list=['smoke', 'either'],
#                                       bw_list_method='nodes')
#     assert np.all(np.isin(model['adjmat'].columns.values, ['smoke', 'either']))
#     model = bn.structure_learning.fit(asia_sampling, methodtype='cs',
#                                       black_list=['asia', 'tub', 'either', 'dysp', 'xray'],
#                                       bw_list_method='nodes')
#     assert np.all(np.isin(model['adjmat'].columns.values, ['smoke', 'lung', 'bronc']))
#     # cl filter
#     model = bn.structure_learning.fit(asia_sampling, methodtype='cl', white_list=['smoke', 'either'],
#                                       bw_list_method='nodes',
#                                       root_node='smoke')
#     assert np.all(model['adjmat'].columns.values == ['smoke', 'either'])
#     # tan
#     model = bn.structure_learning.fit(asia_sampling, methodtype='tan', white_list=['smoke', 'either'],
#                                       bw_list_method='nodes',
#                                       root_node='smoke', class_node='either')
#     assert np.all(model['adjmat'].columns.values == ['smoke', 'either'])
#     # naivebayes
#     model = bn.structure_learning.fit(asia_sampling, methodtype='naivebayes', root_node="smoke")
#     assert np.all(model['adjmat'].columns.values == ['smoke', 'asia', 'tub', 'lung', 'bronc', 'either', 'xray', 'dysp'])


# @pytest.mark.skip(reason='find a faster way to test this')
# def test_compare_pgmpy(sprinkler):
#     andes = bn.fetch(name='andes', as_dataframe=True)

#     # PGMPY
#     est = TreeSearch(andes)
#     dag = est.estimate(estimator_type="tan", class_node='DISPLACEM0')
#     bnq = BayesianNetwork(dag.edges())
#     bnq.fit(andes, estimator=None)  # None means maximum likelihood estimator
#     bn_infer = VariableElimination(bnq)
#     q = bn_infer.query(variables=['DISPLACEM0'], evidence={'RApp1': 1})
#     # print(q)

#     # BNLEARN
#     model = bn.structure_learning.fit(andes, methodtype='tan', class_node='DISPLACEM0', scoretype='bic')
#     model_bn = bn.parameter_learning.fit(model, andes, methodtype='ml')  # maximum likelihood estimator
#     query = bn.inference.fit(model_bn, variables=['DISPLACEM0'], evidence={'RApp1': 1})

#     # DAG COMPARISON
#     assert np.all(model_bn['adjmat'] == model['adjmat'])
#     assert list(dag.edges()) == list(model['model'].edges())
#     assert list(dag.edges()) == model['model_edges']

#     # COMPARE THE CPDs names
#     qbn_cpd = []
#     bn_cpd = []
#     for cpd in bnq.get_cpds(): qbn_cpd.append(cpd.variable)
#     for cpd in model_bn['model'].get_cpds(): bn_cpd.append(cpd.variable)

#     assert len(bn_cpd) == len(qbn_cpd)
#     assert np.all(np.isin(bn_cpd, qbn_cpd))

#     # COMPARE THE CPD VALUES
#     nr_diff = 0
#     for cpd_bnlearn in model_bn['model'].get_cpds():
#         for cpd_pgmpy in bnq.get_cpds():
#             if cpd_bnlearn.variable == cpd_pgmpy.variable:
#                 assert np.all(cpd_bnlearn.values == cpd_pgmpy.values)
#                 # if not np.all(cpd_bnlearn.values==cpd_pgmpy.values):
#                 # print('%s-%s'%(cpd_bnlearn.variable, cpd_pgmpy.variable))
#                 # print(cpd_bnlearn)
#                 # print(cpd_pgmpy)
#                 # nr_diff=nr_diff+1
#                 # input('press enter to see the next difference in CPD.')


@pytest.fixture
def continuous_chain():
    # A -> B -> C, so A and C are independent given B
    rng = np.random.default_rng(0)
    A = rng.normal(size=1000)
    B = A + rng.normal(size=1000)
    C = B + rng.normal(size=1000)
    return pd.DataFrame({'A': A, 'B': B, 'C': C})


@pytest.mark.parametrize('params_pc', [None, {'alpha': 0.01}])
def test_pc_default_ci_test_continuous(continuous_chain, params_pc):
    kwargs = {} if params_pc is None else {'params_pc': params_pc}
    model = bn.structure_learning.fit(continuous_chain, methodtype='pc', **kwargs)
    assert {frozenset(e) for e in model['undirected_edges']} == {frozenset('AB'), frozenset('BC')}


@pytest.mark.parametrize('data_type, ci_test, expected', [
    ('continuous', 'auto', 'pearsonr'),
    ('discrete', 'auto', 'chi_square'),
    ('mixed', 'auto', 'mixed'),
    ('continuous', 'chi_square', 'chi_square'),  # an explicit choice is never replaced
])
def test_default_ci_test(data_type, ci_test, expected):
    assert bn.utils.default_ci_test(data_type, ci_test) == expected


@pytest.mark.parametrize('scoring_method, expected', [
    ('bic', {'bic'}),
    ('aic', {'aic'}),
    (['k2', 'bds'], {'k2', 'bds'}),
    ('auto', {'k2', 'bic', 'bdeu', 'bds'}),
])
def test_structure_scores_discrete(sprinkler, scoring_method, expected):
    model = bn.structure_learning.fit(sprinkler)
    assert set(bn.structure_scores(model, sprinkler, scoring_method=scoring_method)) == expected


def test_structure_scores_gaussian(continuous_chain):
    model = bn.structure_learning.fit(continuous_chain, scoretype='bic-g')
    scores = bn.structure_scores(model, continuous_chain, scoring_method='bic-g')
    assert scores == {'bic-g': model['structure_scores']['bic-g']}


def test_structure_scores_unknown_method(sprinkler):
    model = bn.structure_learning.fit(sprinkler)
    with pytest.raises(ValueError, match='made-up'):
        bn.structure_scores(model, sprinkler, scoring_method='made-up')


@pytest.mark.parametrize('methodtype', ['hc', 'tabu', 'ex'])
def test_no_deprecated_pgmpy_scores_and_search(methodtype):
    df = pd.DataFrame(np.random.RandomState(0).randint(0, 2, (200, 3)), columns=list('ABC'))
    df['C'] = df['A']
    for scoretype in ['bic', 'k2', 'bdeu', 'bds', 'aic', 'ebic', 'bdj', 'fnml', 'qnml']:
        assert isinstance(bn.structure_learning.SetScoringType(df, scoretype)[0], BaseStructureScore)
    start_dag = bn.make_DAG([('A', 'B'), ('B', 'C')])['model'] if methodtype != 'ex' else None
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*removed in v1.3.0', category=FutureWarning)
        model = bn.structure_learning.fit(df, methodtype=methodtype, start_dag=start_dag)
    assert {frozenset(edge) for edge in model['model_edges']} == {frozenset('AC')}
    # The start_dag of the user is not changed
    if start_dag is not None: assert set(start_dag.edges()) == {('A', 'B'), ('B', 'C')}
