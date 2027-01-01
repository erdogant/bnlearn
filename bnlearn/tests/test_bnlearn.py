# pip install pytest
# pytest -v

import importlib

import pytest
import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD
from pgmpy.sampling import BayesianModelSampling
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests


def test_get_parents():
    edges = [('A', 'B'), ('A', 'C'), ('B', 'D')]
    expected = {'B': ['A'], 'C': ['A'], 'D': ['B'], 'A': []}
    result = bn.get_parents(edges)
    assert result == expected

def test_generate_cpt_no_parents():
    cpt = bn.generate_cpt('X', parents=[], variable_card=2)
    assert isinstance(cpt, TabularCPD)
    assert cpt.variable == 'X'
    assert cpt.variable_card == 2

def test_generate_cpt_with_parents_uniform():
    cpt = bn.generate_cpt('Y', parents=['X'], variable_card=3)
    assert cpt.variable_card == 3
    expected = [[1/3]*3 for _ in range(3)]
    np.testing.assert_array_almost_equal(cpt.values, expected)

def test_generate_cpt_with_rulebook_binary():
    rulebook = {'Z': lambda x: 0.9 if x == 1 else 0.2}
    cpt = bn.generate_cpt('Z', parents=['X'], variable_card=2, rulebook=rulebook)
    np.testing.assert_array_almost_equal(cpt.values, [[0.8, 0.1], [0.2, 0.9]])

def test_build_cpts_from_structure():
    edges = [('A', 'B'), ('A', 'C')]
    cpts = bn.build_cpts_from_structure(edges, variable_card=2)
    assert len(cpts) == 3
    assert all(isinstance(cpt, TabularCPD) for cpt in cpts)

def test_make_DAG_methods():
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    # Check empty methodtype
    DAG = bn.make_DAG(edges, CPD=None, methodtype=None)
    assert DAG is None

    DAG = bn.make_DAG(edges, CPD=None, methodtype='naivebayes')
    assert DAG['adjmat'].shape==(4, 4)
    assert len(DAG['model'].get_cpds())==4
    assert len(DAG['model_edges'])==3
    G = bn.plot(DAG)
    assert set(G)==set(['fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'])
    d_table = bn.print_CPD(DAG)
    set(d_table.keys())==set(DAG['model'].nodes)

    DAG = bn.make_DAG(edges, CPD=None, methodtype='bayes')
    assert DAG['adjmat'].shape==(4, 4)
    assert len(DAG['model'].get_cpds())==4
    assert len(DAG['model_edges'])==3
    G = bn.plot(DAG)
    assert set(G)==set(['fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'])
    d_table = bn.print_CPD(DAG)
    set(d_table.keys())==set(DAG['model'].nodes)

    DAG = bn.make_DAG(edges, CPD=None, methodtype='DBN')
    assert DAG['adjmat'].shape==(8, 8)
    assert len(DAG['model'].get_cpds())==4
    assert len(DAG['model_edges'])==6
    G = bn.plot(DAG)
    assert set(G)==set(['fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'])
    d_table = bn.print_CPD(DAG)
    set(d_table.keys())==set(DAG['model'].nodes)

    DAG = bn.make_DAG(edges, CPD=None, methodtype='markov')
    assert DAG['adjmat'].shape==(4, 4)
    assert len(DAG['model_edges'])==3
    G = bn.plot(DAG)
    assert set(G)==set(['fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'])
    d_table = bn.print_CPD(DAG)
    set(d_table.keys())==set(DAG['model'].nodes)


def test_QUERY():
    # Load example DataFrame
    df = bn.fetch('titanic', as_dataframe=True)
    dfhot, dfnum = bn.df2onehot(df)
    # Train model
    model_as = bn.structure_learning.fit(dfnum, methodtype='hc', scoretype='bic')
    model_as_p = bn.parameter_learning.fit(model_as, dfnum, methodtype='bayes')
    # Do the inference
    variables_list = [['Sex', 'Parch', 'SibSp'], ['Sex', 'Parch'], ['Sex']]
    evidences_list = [{'Survived': 0, 'Pclass': 1, 'Embarked': 1}, {'Survived': 0, 'Pclass': 1}, {'Survived': 0}]
    sizes = [(48, 4), (48, 4), (48, 4), (8, 3), (8, 3), (8, 3), (2, 2), (2, 2), (2, 2)]
    i = 0
    for variables in variables_list:
        for evidences in evidences_list:
            query = bn.inference.fit(model_as_p, variables=variables, evidence=evidences, to_df=True)
            assert query.df.shape == sizes[i]
            assert list(query.df.columns) == variables + ['p']
            i = i + 1

    query = bn.inference.fit(model_as_p, variables=['Sex', 'Parch', 'SibSp'], evidence={'Survived': 0, 'Pclass': 1}, to_df=True)
    q = bn.query2df(query, variables=['SibSp', 'Sex'])
    assert q.shape == (48, 3)
    assert list(q.columns) == ['SibSp', 'Sex', 'p']


def test_fetch():
    import bnlearn as bn
    DAG = bn.fetch('sprinkler')
    # TEST 1: check output is unchanged
    assert DAG.keys() == {'model', 'adjmat'}
    # TEST 2: Check model output is unchanged
    assert DAG['adjmat'].sum().sum() == 4
    # TEST 3:
    assert 'bayesiannetwork' in str(type(DAG['model'])).lower()
    # TEST 4:
    # DAG = bn.fetch('alarm')
    # assert DAG.keys() == {'model', 'adjmat'}
    # DAG = bn.fetch('andes')
    # assert DAG.keys() == {'model', 'adjmat'}
    # DAG = bn.fetch('asia')
    # assert DAG.keys() == {'model', 'adjmat'}


def test_make_DAG():
    edges = [('Cloudy', 'Sprinkler')]
    methodtypes = ['bayes', 'naivebayes']
    for methodtype in methodtypes:
        DAG = bn.make_DAG(edges, methodtype=methodtype)
        # TEST 1
        if methodtype == 'bayes':
            assert 'bayesiannetwork' in str(type(DAG['model'])).lower()
        else:
            assert 'pgmpy.models.NaiveBayes.NaiveBayes' in str(type(DAG['model']))
    # TEST 2
    cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.3], [0.7]])
    cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]],
                               evidence=['Cloudy'], evidence_card=[2])
    assert bn.make_DAG(DAG, CPD=[cpt_cloudy, cpt_sprinkler], checkmodel=True)
    # TEST 3
    assert set(DAG.keys()) == {'adjmat', 'model', 'methodtype', 'model_edges'}


def test_print_cpd_propagates_conversion_errors(monkeypatch):
    model = bn.fetch('sprinkler')
    bnlearn_module = importlib.import_module('bnlearn.bnlearn')

    def fail_conversion(*args, **kwargs):
        raise RuntimeError('conversion failed')

    monkeypatch.setattr(bnlearn_module, 'query2df', fail_conversion)
    with pytest.raises(RuntimeError, match='conversion failed'):
        bn.print_CPD(model)


@pytest.fixture
def sprinkler_dag():
    return bn.fetch('Sprinkler')


def test_sampling_bayes(sprinkler_dag):
    n = np.random.randint(10, 1000)
    model = bn.fetch('sprinkler')
    df = bn.sampling(model, n=n, methodtype='bayes')
    assert df.shape == (n, 4)


def test_sampling_gibbs(sprinkler_dag):
    n = np.random.randint(10, 1000)
    DAG = bn.fetch('sprinkler')
    df = bn.sampling(DAG, n=n, methodtype='gibbs')
    assert df.shape == (n, 4)


def test_sampling_conditional():
    # Conditional (rejection) sampling: every returned sample must satisfy the evidence.
    n = np.random.randint(10, 500)
    model = bn.fetch('sprinkler')
    df = bn.sampling(model, n=n, evidence={'Rain': 1, 'Cloudy': 0})
    assert df.shape == (n, 4)
    assert (df['Rain'] == 1).all()
    assert (df['Cloudy'] == 0).all()


def test_sampling_evidence_errors():
    model = bn.fetch('sprinkler')
    # Evidence variable not in the model
    with pytest.raises(ValueError):
        bn.sampling(model, n=10, evidence={'DoesNotExist': 1})
    # Evidence state outside the variable's state space must fail fast rather than
    # hang the rejection sampler (which would loop forever waiting to accept a
    # sample that can never occur).
    with pytest.raises(ValueError):
        bn.sampling(model, n=10, evidence={'Rain': 99})
    # Gibbs does not support evidence
    with pytest.raises(ValueError):
        bn.sampling(model, n=10, methodtype='gibbs', evidence={'Rain': 1})
    # Unknown methodtype
    with pytest.raises(ValueError):
        bn.sampling(model, n=10, methodtype='does_not_exist')


def test_sampling_rejects_jointly_impossible_evidence(monkeypatch):
    cpd_a = TabularCPD(variable='A', variable_card=2, values=[[0.5], [0.5]])
    cpd_b = TabularCPD(variable='B', variable_card=2, values=[[1, 0], [0, 1]],
                       evidence=['A'], evidence_card=[2])
    model = bn.make_DAG([('A', 'B')], CPD=[cpd_a, cpd_b], checkmodel=True)

    def fail_if_called(*args, **kwargs):
        pytest.fail('rejection_sample must not run for zero-probability evidence')

    monkeypatch.setattr(BayesianModelSampling, 'rejection_sample', fail_if_called)
    with pytest.raises(ValueError, match='zero probability'):
        bn.sampling(model, n=1, evidence={'A': 0, 'B': 1})


def test_sampling_evidence_possibility_check_does_not_underflow(monkeypatch):
    import importlib

    sampling_module = importlib.import_module('bnlearn.sampling')

    class TinyConditionalDistribution:
        values = np.array([1e-100])

        @staticmethod
        def get_state_no(var, state):
            return 0

    class TinyConditionalInference:
        def __init__(self, model):
            pass

        def query(self, variables, evidence, show_progress):
            return TinyConditionalDistribution()

    monkeypatch.setattr(sampling_module, 'VariableElimination', TinyConditionalInference)

    # The product of four non-zero 1e-100 factors underflows to zero, but the
    # evidence is still possible and must not be rejected as impossible.
    evidence = {'A': 1, 'B': 1, 'C': 1, 'D': 1}
    assert sampling_module._evidence_is_possible(evidence, model=None)


# def test_to_undirected():
#     # TEST 1:
#     randdata = ['sprinkler', 'alarm', 'andes', 'asia', 'sachs']
#     n = np.random.randint(0, len(randdata))
#     DAG = bn.fetch(randdata[n], with_cpt=False)
#     assert (DAG['adjmat'].sum().sum() * 2) == bn.to_undirected(DAG['adjmat']).sum().sum()


def test_compare():
    DAG = bn.fetch('sprinkler')
    G = bn.compare(DAG, DAG, showfig=False)
    assert np.all(G[0] == [[12, 0], [0, 4]])


def test_adjmat2vec():
    DAG = bn.fetch('sprinkler')
    out = bn.adjmat2vec(DAG['adjmat'])
    assert np.all(out['source'] == ['Cloudy', 'Cloudy', 'Sprinkler', 'Rain'])


def test_vec2adjmat():
    DAG = bn.fetch('sprinkler')
    out = bn.adjmat2vec(DAG['adjmat'])
    # TEST: conversion
    assert bn.vec2adjmat(out['source'], out['target']).shape == DAG['adjmat'].shape


def test_parameter_learning():
    df = bn.fetch(as_dataframe=True)
    model = bn.fetch('sprinkler', with_cpt=False)
    model_update = bn.parameter_learning.fit(model, df)
    assert [*model_update.keys()] == ['model',
     'adjmat',
     'config',
     'independence_test',
     'continuous_cpds',
     'model_edges',
     'structure_scores']


def test_inference():
    DAG = bn.fetch('sprinkler')
    q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1}, to_df=False)
    assert 'pgmpy.factors.discrete.DiscreteFactor.DiscreteFactor' in str(type(q1))
    assert q1.df is None
    q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1}, to_df=True)
    assert q1.df is not None


def test_query2df():
    DAG = bn.fetch('sprinkler')
    query = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1}, to_df=False)
    df = bn.query2df(query)
    assert df.shape == (2, 2)
    assert np.all(df.columns == ['Wet_Grass', 'p'])
    query = bn.inference.fit(DAG, variables=['Wet_Grass', 'Sprinkler'], evidence={'Rain': 1, 'Cloudy': 1}, to_df=False)
    df = bn.query2df(query)
    assert np.all(np.isin(df.columns, ['Sprinkler', 'Wet_Grass', 'p']))
    assert df.shape == (4, 3)

    # Load example mixed dataset
    df_raw = bn.fetch(name='titanic', as_dataframe=True)
    # Convert to onehot
    dfhot, dfnum = bn.df2onehot(df_raw)
    dfnum.loc[0:50, 'Survived'] = 2
    # Structure learning
    DAG = bn.structure_learning.fit(dfnum, methodtype='hc', black_list=['Embarked', 'Parch', 'Name'],
                                    bw_list_method='edges')
    # Parameter learning
    model = bn.parameter_learning.fit(DAG, dfnum)
    # Make inference
    q1 = bn.inference.fit(model, variables=['Survived'], evidence={'Sex': True, 'Pclass': True})
    df = bn.query2df(q1)
    assert np.all(df == q1.df)
    assert df.shape == (3, 2)


def test_inference_groupby():
    DAG = bn.fetch('sprinkler')
    query = bn.inference.fit(DAG, variables=['Wet_Grass', 'Rain', 'Sprinkler'],
                             evidence={'Cloudy': 1}, groupby=['Rain'])
    expected = pd.DataFrame({'Wet_Grass': [0, 1], 'Rain': [0, 1],
                             'Sprinkler': [0, 0], 'p': [0.18, 0.648]})
    pd.testing.assert_frame_equal(query.df, expected, check_dtype=False)


def test_query2df_groupby_without_variables():
    DAG = bn.fetch('sprinkler')
    query = bn.inference.fit(DAG, variables=['Wet_Grass', 'Rain'], to_df=False)
    df = bn.query2df(query, groupby=['Rain'])
    expected = bn.query2df(query, variables=query.scope(), groupby=['Rain'])
    pd.testing.assert_frame_equal(df, expected)


# def test_predict():
#     df = bn.fetch('asia', as_dataframe=True)
#     edges = [('smoke', 'lung'),
#              ('smoke', 'bronc'),
#              ('lung', 'xray'),
#              ('bronc', 'xray')]

#     # Make the actual Bayesian DAG
#     DAG = bn.make_DAG(edges)
#     model = bn.parameter_learning.fit(DAG, df)
#     # Generate some data based on DAG
#     Xtest = bn.sampling(model, n=100)
#     out = bn.predict(model, Xtest, variables=['bronc', 'xray'])
#     assert np.all(np.isin(out.columns, ['bronc', 'xray', 'p']))
#     assert out.shape == (100, 3)
#     out = bn.predict(model, Xtest, variables=['smoke', 'bronc', 'lung', 'xray'])
#     assert np.all(np.isin(out.columns, ['xray', 'bronc', 'lung', 'smoke', 'p']))
#     assert out.shape == (100, 5)
#     out = bn.predict(model, Xtest, variables='smoke')
#     assert np.all(out.columns == ['smoke', 'p'])
#     assert out.shape == (100, 2)


def test_topological_sort():
    DAG = bn.fetch('sprinkler')
    # Check DAG input
    assert bn.topological_sort(DAG, 'Rain') == ['Rain', 'Wet_Grass']
    assert bn.topological_sort(DAG) == ['Cloudy', 'Sprinkler', 'Rain', 'Wet_Grass']
    # Different inputs
    assert bn.topological_sort(DAG['adjmat'], 'Rain') == ['Rain', 'Wet_Grass']
    assert bn.topological_sort(bn.adjmat2vec(DAG['adjmat']), 'Rain')
    # Check model output
    df = bn.fetch('sprinkler', as_dataframe=True)
    model = bn.structure_learning.fit(df, methodtype='chow-liu', root_node='Wet_Grass')
    assert bn.topological_sort(model, 'Rain') == ['Rain', 'Cloudy', 'Sprinkler']


def test_adjmat_with_reordered_columns():
    adjmat = pd.DataFrame([[0, 0], [-0.25, 0]], index=['A', 'B'], columns=['A', 'B'])
    for matrix in (adjmat, adjmat[['B', 'A']]):
        assert list(bn.adjmat2dict(matrix).items()) == [('A', []), ('B', ['A'])]
        assert bn.topological_sort(matrix) == ['B', 'A']
        undirected = bn.to_undirected(matrix)
        assert undirected.loc['A', 'B'] and undirected.loc['B', 'A']
        assert not undirected.loc['A', 'A'] and not undirected.loc['B', 'B']


# def test_save():
#     # Load asia DAG
#     df = bn.fetch('asia', as_dataframe=True)
#     model = bn.structure_learning.fit(df, methodtype='tan', class_node='lung')
#     bn.save(model, overwrite=True)
#     # Load the DAG
#     model_load = bn.load()
#     assert model.keys() == model_load.keys()
#     for key in model.keys():
#         if not key == 'model':
#             assert np.all(model[key] == model_load[key])

#     edges = [('smoke', 'lung'),
#              ('smoke', 'bronc'),
#              ('lung', 'xray'),
#              ('bronc', 'xray')]

#     # Make the actual Bayesian DAG
#     DAG = bn.make_DAG(edges)
#     # Save the DAG
#     bn.save(DAG, overwrite=True)
#     # Load the DAG
#     DAGload = bn.load()
#     # Compare
#     assert DAG.keys() == DAGload.keys()
#     for key in DAG.keys():
#         if not key == 'model':
#             assert np.all(DAG[key] == DAGload[key])

#     # Learn its parameters from data and perform the inference.
#     model = bn.parameter_learning.fit(DAG, df)
#     # Save the DAG
#     bn.save(model, overwrite=True)
#     # Load the DAG
#     model_load = bn.load()
#     # Compare
#     assert model.keys() == model_load.keys()
#     for key in model.keys():
#         if not key == 'model':
#             assert np.all(model[key] == model_load[key])


def test_independence_test():
    df = bn.fetch(name='sprinkler', as_dataframe=True)
    # Structure learning of sampled dataset
    model = bn.structure_learning.fit(df)
    # Compute edge weights based on chi_square test statistic
    tests = ['chi_square', 'g_sq', 'log_likelihood', 'freeman_tuckey', 'modified_log_likelihood', 'neyman', 'cressie_read']
    for test in tests:
        model = bn.independence_test(model, df, test=test)
        assert model.get('independence_test', None) is not None
        assert set(model['independence_test'].columns) == {test, 'dof', 'p_value', 'source', 'stat_test', 'target'}
        assert model['independence_test'].columns[-2] == test
        assert np.any(model['independence_test']['stat_test'])
        assert model['independence_test'].shape[0] > 1

    # Run 10 times with random data
    for i in np.arange(0, 10):
        df = bn.fetch(name='random_discrete', as_dataframe=True)
        # Parameter learning
        model = bn.structure_learning.fit(df)
        # Test for independence
        assert bn.independence_test(model, df, prune=False)
        # Test for independence
        assert bn.independence_test(model, df, prune=True)


def test_edge_properties():
    # Example 1
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    # Create DAG and store in model
    model = bn.make_DAG(edges)
    edge_properties = bn.get_edge_properties(model)
    # Check availability of properties
    assert edge_properties[('A', 'B')].get('color')
    assert edge_properties[('A', 'B')].get('weight')
    assert edge_properties[('A', 'C')].get('color')
    assert edge_properties[('A', 'C')].get('weight')
    assert edge_properties[('A', 'D')].get('color')
    assert edge_properties[('A', 'D')].get('weight')
    # Make plot
    # assert bn.plot(model, edge_properties=edge_properties, output='static')
    # assert bn.plot(model, output='static')

    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    # Create DAG and store in model
    methodtypes = ['bayes', 'naivebayes']
    for methodtype in methodtypes:
        model = bn.make_DAG(edges, methodtype=methodtype)
        # Remove methodtype
        model['methodtype'] = ''
        # Check if it is restored to the correct methodtype
        model = bn.make_DAG(model['model'])
        assert model['methodtype'] == methodtype

    # Load asia DAG
    df = bn.fetch(name='sprinkler', as_dataframe=True)
    # Structure learning of sampled dataset
    model = bn.structure_learning.fit(df)
    edge_properties1 = bn.get_edge_properties(model)
    assert np.all(pd.DataFrame(edge_properties1).iloc[1, :] == 1)
    # Compute edge weights based on chi_square test statistic
    model = bn.independence_test(model, df, test='chi_square')
    # Get the edge properties
    edge_properties2 = bn.get_edge_properties(model)
    assert np.sum(pd.DataFrame(edge_properties2).iloc[1, :] > 1) > len(edge_properties2) - 2


def test_structure_scores():
    # Example 1
    # Load example dataset
    df = bn.fetch('sprinkler', as_dataframe=True)
    edges = [('Cloudy', 'Sprinkler'),
             ('Cloudy', 'Rain'),
             ('Sprinkler', 'Wet_Grass'),
             ('Rain', 'Wet_Grass')]

    # Make the actual Bayesian DAG
    DAG = bn.make_DAG(edges)
    model = bn.parameter_learning.fit(DAG, df)
    assert set([*model['structure_scores'].keys()]) == {'bdeu', 'bds', 'bic', 'k2'}
    assert np.all(np.round([*model['structure_scores'].values()]) == np.array([-1953., -1953., -1954., -1961.]))
    # Print CPDs
    CPD = bn.print_CPD(model)
    bn.check_model(CPD)
    bn.check_model(model)

    df = bn.fetch('sprinkler', as_dataframe=True)
    model = bn.structure_learning.fit(df)
    assert set([*model['structure_scores'].keys()]) ==  {'bdeu', 'bds', 'bic', 'k2'}


def test_weighted_adjmat_keeps_all_edges():
    """An edge is any weight that is not zero, such as the coefficients of LiNGAM and linear-Gaussian models."""
    adjmat = pd.DataFrame([[0, 3.0, -0.4], [0, 0, 0.2], [0, 0, 0]], index=['A', 'B', 'C'], columns=['A', 'B', 'C'])
    edges = {('A', 'B'), ('A', 'C'), ('B', 'C')}

    model = bn.to_bayesiannetwork(adjmat)
    assert set(model.edges()) == edges
    assert set(bn.to_bayesiannetwork({'adjmat': adjmat}).edges()) == edges

    undirected = bn.to_undirected(adjmat)
    assert undirected.equals(bn.to_undirected(adjmat != 0))
    assert undirected.sum().sum() == 2 * len(edges)


def test_to_bayesiannetwork_after_lingam():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=500)
    y = 0.5 * x + rng.uniform(size=500)
    z = -0.6 * y + rng.uniform(size=500)
    model = bn.structure_learning.fit(pd.DataFrame({'x': x, 'y': y, 'z': z}), methodtype='direct-lingam')
    assert len(model['model_edges']) >= 2
    assert set(bn.to_bayesiannetwork(model).edges()) == set(model['model_edges'])
