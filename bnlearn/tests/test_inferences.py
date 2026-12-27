import pytest
import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests


def test_inference_sprinkler_example():
# Define the causal dependencies based on your expert/domain knowledge.

    # Define the network structure
    edges = [
        ('Cloudy', 'Sprinkler'),
        ('Cloudy', 'Rain'),
        ('Sprinkler', 'Wet_Grass'),
        ('Rain', 'Wet_Grass'),
    ]

    # Create the DAG
    model = bn.make_DAG(edges)
    DAG = model['model']
    CPDs = {}
    for cpd in DAG.get_cpds():
        CPDs[cpd.variable] = bn.query2df(cpd)['p']


    # Check that the CPDs match the expected output (all probabilities 0.5)
    expected_cpds = {
        'Sprinkler': [0.5, 0.5, 0.5, 0.5],
        'Rain': [0.5, 0.5, 0.5, 0.5],
        'Wet_Grass': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        'Cloudy': [0.5, 0.5],
    }
    for var, expected_probs in expected_cpds.items():
        assert var in CPDs
        actual = CPDs[var].reset_index(drop=True)
        np.testing.assert_allclose(actual.values, expected_probs, rtol=1e-6)


    # Define CPDs
    cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.3], [0.7]])
    cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                          values=[[0.8, 0.2],
                                  [0.2, 0.8]],
                          evidence=['Cloudy'], evidence_card=[2])
    cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                               values=[[0.5, 0.9],
                                       [0.5, 0.1]],
                               evidence=['Cloudy'], evidence_card=[2])
    cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                               values=[[1, 0.1, 0.1, 0.01],
                                       [0, 0.9, 0.9, 0.99]],
                               evidence=['Sprinkler', 'Rain'],
                               evidence_card=[2, 2])

    # Create the DAG with CPDs
    model = bn.make_DAG(edges, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass])


    DAG = model['model']
    CPDs = {}
    for cpd in DAG.get_cpds():
        CPDs[cpd.variable] = bn.query2df(cpd)['p']


    # Check that the CPDs match the expected output (provided values)
    expected_cpds = {
        'Cloudy': [0.3, 0.7],
        'Sprinkler': [0.5, 0.9, 0.5, 0.1],
        'Rain': [0.8, 0.2, 0.2, 0.8],
        'Wet_Grass': [1.00, 0.10, 0.10, 0.01, 0.00, 0.90, 0.90, 0.99],
    }
    # Perform inference
    q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Sprinkler': 0}, to_df=True)

    # Assert the result is a DataFrame with correct columns and shape
    assert hasattr(q1, 'df')
    assert q1.df is not None
    assert 'Wet_Grass' in q1.df.columns
    assert 'p' in q1.df.columns
    assert q1.df.shape[0] == 2  # Wet_Grass is binary
    # Probabilities should sum to 1
    assert abs(q1.df['p'].sum() - 1.0) < 1e-6




def test_inference_do_operator():
    # Ground truth computed by hand from the sprinkler CPDs:
    # P(W=1|S=1) weights Cloudy by P(C|S=1) (observation), whereas
    # P(W=1|do(S=1)) cuts Cloudy->Sprinkler and weights by the prior P(C).
    model = bn.fetch('sprinkler')

    def p1(query):
        return float(query.df.loc[query.df['Wet_Grass'] == 1, 'p'].iloc[0])

    observational = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Sprinkler': 1})
    assert p1(observational) == pytest.approx(0.927, abs=1e-3)

    interventional = bn.inference.fit(model, variables=['Wet_Grass'], do={'Sprinkler': 1})
    assert p1(interventional) == pytest.approx(0.945, abs=1e-3)
    assert abs(interventional.df['p'].sum() - 1.0) < 1e-6

    # do and evidence combine: conditioning the intervened network on Cloudy=1
    combined = bn.inference.fit(model, variables=['Wet_Grass'], do={'Sprinkler': 1}, evidence={'Cloudy': 1})
    assert p1(combined) == pytest.approx(0.972, abs=1e-3)

    # Evidence on a variable outside the intervention's adjustment set: in the
    # mutilated network Wet_Grass depends only on its parents, so this is
    # exactly P(W=1|S=1,R=1)=0.99 from the CPT. (pgmpy's adjustment-based
    # CausalInference.query returns 0.9612 here.)
    outside = bn.inference.fit(model, variables=['Wet_Grass'], do={'Sprinkler': 1}, evidence={'Rain': 1})
    assert p1(outside) == pytest.approx(0.99, abs=1e-6)

    # The other query options keep working with do
    marginals = bn.inference.fit(model, variables=['Wet_Grass', 'Rain'], do={'Sprinkler': 1}, joint=False, to_df=False)
    assert set(marginals.keys()) == {'Wet_Grass', 'Rain'}

    # interventions are labeled as do(X) in the readable summary
    assert 'do(Sprinkler)=1' in interventional.text


def test_inference_do_operator_related_targets():
    # Intervening on causally related nodes (A is a parent of B): the mutilated
    # network holds both fixed, so P(C=1|do(A=1),do(B=1)) = P(C=1|A=1,B=1) = 1.
    # (pgmpy's adjustment-based CausalInference.query returns 0.7 here.)
    edges = [('A', 'B'), ('A', 'C'), ('B', 'C')]
    cpt_a = TabularCPD(variable='A', variable_card=2, values=[[0.6], [0.4]])
    cpt_b = TabularCPD(variable='B', variable_card=2,
                       values=[[0.7, 0.2],
                               [0.3, 0.8]],
                       evidence=['A'], evidence_card=[2])
    cpt_c = TabularCPD(variable='C', variable_card=2,
                       values=[[0.5, 0.5, 0.5, 0.0],
                               [0.5, 0.5, 0.5, 1.0]],
                       evidence=['A', 'B'], evidence_card=[2, 2])
    model = bn.make_DAG(edges, CPD=[cpt_a, cpt_b, cpt_c])

    query = bn.inference.fit(model, variables=['C'], do={'A': 1, 'B': 1})
    assert float(query.df.loc[query.df['C'] == 1, 'p'].iloc[0]) == pytest.approx(1.0, abs=1e-6)


def test_inference_do_operator_validation():
    model = bn.fetch('sprinkler')
    with pytest.raises(Exception, match='do'):
        bn.inference.fit(model, variables=['Wet_Grass'], do={'NotANode': 1})
    with pytest.raises(Exception, match='both'):
        bn.inference.fit(model, variables=['Wet_Grass'], do={'Rain': 1}, evidence={'Rain': 1})


def test_make_DAG_naivebayes():
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    DAG = bn.make_DAG(edges, methodtype='naivebayes')
    fig = bn.plot(DAG)
    assert isinstance(DAG, dict)
    assert 'model' in DAG and 'adjmat' in DAG
    assert set(fig).issuperset({'fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'})


def test_make_DAG_naivebayes_with_cpd():
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    CPD = bn.build_cpts_from_structure(edges, variable_card=3)
    DAG2 = bn.make_DAG(edges, CPD=CPD, methodtype='naivebayes')
    fig = bn.plot(DAG2)
    assert isinstance(DAG2, dict)
    assert 'model' in DAG2 and 'adjmat' in DAG2
    assert set(fig).issuperset({'fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'})


def test_make_DAG_markov():
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    DAG = bn.make_DAG(edges, methodtype='markov')
    fig = bn.plot(DAG)
    assert isinstance(DAG, dict)
    assert 'model' in DAG and 'adjmat' in DAG
    assert set(fig).issuperset({'fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'})


def test_make_DAG_DBN():
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    DAG = bn.make_DAG(edges, methodtype='DBN')
    fig = bn.plot(DAG)
    assert isinstance(DAG, dict)
    assert 'model' in DAG and 'adjmat' in DAG
    assert set(fig).issuperset({'fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'})

    # Set custom timeslice
    edges_ts = [(('A', 0), ('B', 1)), (('A', 0), ('C', 0)), (('A', 0), ('D', 0))]
    DAG_ts = bn.make_DAG(edges_ts, methodtype='DBN')
    fig_ts = bn.plot(DAG_ts)
    assert isinstance(DAG_ts, dict)
    assert 'model' in DAG_ts and 'adjmat' in DAG_ts
    assert set(fig_ts).issuperset({'fig', 'ax', 'pos', 'G', 'node_properties', 'edge_properties'})



# %% Hybrid inference / sampling
def test_inference_linear_gaussian_query():
    import pandas as pd
    rng = np.random.default_rng(5)
    n = 300
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.4, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g', max_iter=300)
    fitted = bn.parameter_learning.fit(model, df, methodtype='linear-gaussian')
    q = bn.inference.fit(fitted, variables=['Y'], evidence={'X': 0.0})
    assert hasattr(q, 'means')
    assert 'Y' in q.means
    assert np.isfinite(q.means['Y'])


def test_inference_linear_gaussian_do():
    import pandas as pd
    rng = np.random.default_rng(6)
    n = 300
    x = rng.normal(size=n)
    y = 1.5 * x + rng.normal(scale=0.4, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g', max_iter=300)
    fitted = bn.parameter_learning.fit(model, df, methodtype='linear-gaussian')
    q = bn.inference.fit(fitted, variables=['Y'], do={'X': 1.0})
    assert 'Y' in q.means
    assert np.isfinite(q.means['Y'])


def test_inference_sample_linear_gaussian():
    import pandas as pd
    from bnlearn.sampling import sampling as bn_sampling
    rng = np.random.default_rng(7)
    n = 200
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({'X': x, 'Y': y})
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g', max_iter=200)
    fitted = bn.parameter_learning.fit(model, df, methodtype='linear-gaussian')
    samples = bn_sampling(fitted, methodtype='auto', n=50, seed=0, evidence=None, do=None)
    assert isinstance(samples, pd.DataFrame)
    assert samples.shape[0] == 50
    assert set(samples.columns) >= {'X', 'Y'}


def test_inference_cg_continuous_query():
    import pandas as pd
    rng = np.random.default_rng(8)
    n = 400
    fail = rng.integers(0, 2, size=n)
    torque = rng.normal(size=n) + fail * 2.0
    df = pd.DataFrame({'fail': fail, 'torque': torque})
    model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg', max_iter=400)
    fitted = bn.parameter_learning.fit(model, df, methodtype='cg')
    # Query continuous node given discrete evidence
    q = bn.inference.fit(fitted, variables=['torque'], evidence={'fail': 1})
    if hasattr(q, 'means'):
        assert 'torque' in q.means
        assert np.isfinite(q.means['torque'])
    else:
        # hybrid combined dict
        assert 'continuous' in q
        assert 'torque' in q['continuous'].means


@pytest.fixture
def prediction_model():
    return bn.make_DAG([('A', 'B')], CPD=[
        TabularCPD('A', 2, [[0.3], [0.7]]),
        TabularCPD('B', 2, [[0.9, 0.1], [0.1, 0.9]],
                   evidence=['A'], evidence_card=[2],
                   state_names={'A': [0, 1], 'B': ['no', 'yes']}),
    ])


@pytest.mark.parametrize('n_rows', [0, 1, 3])
@pytest.mark.parametrize('to_df', [True, False])
def test_predict_without_evidence(prediction_model, n_rows, to_df):
    frame = pd.DataFrame({'B': ['no'] * n_rows}, index=['sample'] * n_rows)
    out = bn.predict(prediction_model, frame, variables='B', to_df=to_df, verbose=0)
    assert isinstance(out, pd.DataFrame if to_df else list)
    records = out.to_dict('records') if to_df else out
    assert len(records) == n_rows
    for row in records:
        assert row['B'] == 'yes'
        # P(B=yes) = .3*.1 + .7*.9, without observing A.
        assert row['p'] == pytest.approx(0.66)


def test_predict_all_variables_without_evidence(prediction_model, monkeypatch):
    frame = pd.DataFrame({'A': [0, 1, 0], 'B': ['no', 'no', 'yes']}, index=['z', 'a', 'z'])
    original_fit = bn.inference.fit
    evidence_calls = []

    def counted_fit(*args, **kwargs):
        evidence_calls.append(kwargs['evidence'])
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(bn.inference, 'fit', counted_fit)
    out = bn.predict(prediction_model, frame, variables=['A', 'B'], verbose=0)
    assert out['A'].tolist() == [1, 1, 1]
    assert out['B'].tolist() == ['yes', 'yes', 'yes']
    # The most probable joint state has probability .7*.9.
    np.testing.assert_allclose(out['p'], 0.63)
    assert evidence_calls == [{}]


def test_predict_keeps_state_types_of_each_variable():
    # Sprinkler has integer states and Rain has text states
    df = bn.fetch('sprinkler', as_dataframe=True, n=1000)
    df['Rain'] = df['Rain'].map({0: 'no', 1: 'yes'})
    edges = [('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain'), ('Sprinkler', 'Wet_Grass'), ('Rain', 'Wet_Grass')]
    model = bn.parameter_learning.fit(bn.make_DAG(edges), df, verbose=0)

    out = bn.predict(model, df, variables=['Sprinkler', 'Rain'], verbose=0)
    assert set(out['Sprinkler']) <= {0, 1}
    assert set(out['Rain']) <= {'no', 'yes'}
    # Same dtype as when Sprinkler is the only predicted variable
    single = bn.predict(model, df.drop(columns='Rain'), variables=['Sprinkler'], verbose=0)
    assert out['Sprinkler'].dtype == single['Sprinkler'].dtype
