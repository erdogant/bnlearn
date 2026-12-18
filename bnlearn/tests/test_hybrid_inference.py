"""Mixed discrete/continuous (conditional Gaussian) models: parameter learning, inference and sampling.

Every expected value is derived analytically or by numerical integration from the data generating
process, not from the implementation. Inference uses likelihood weighting, so tolerances reflect
Monte Carlo error (n_samples=40000, fixed seed).
"""
import numpy as np
import pandas as pd
import pytest
from scipy import integrate
from scipy.stats import norm

import bnlearn as bn

N_SAMPLES = 40000
SEED = 0


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def prob(query, variable, state):
    """P(variable=state) from a discrete query result."""
    return float(query.values[list(query.state_names[variable]).index(state)])


def query(model, variables, evidence=None, do=None):
    return bn.inference.fit(model, variables=variables, evidence=evidence, do=do, to_df=False, n_samples=N_SAMPLES, seed=SEED)


# %% Fixtures
@pytest.fixture(scope='module')
def logistic_model():
    """X ~ N(0,1); D | X ~ Bernoulli(sigmoid(2 X - 0.5)): a continuous parent of a discrete node."""
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=n)
    d = (rng.random(n) < sigmoid(2.0 * x - 0.5)).astype(int)
    df = pd.DataFrame({'X': x, 'D': d})
    dag = bn.make_DAG([('X', 'D')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df, methodtype='cg')


@pytest.fixture(scope='module')
def switching_model():
    """A ~ Bernoulli(0.5); H ~ N(0,1); C = 2 H + 1.5 A + N(0, 0.5^2). Edges A->C and H->C."""
    rng = np.random.default_rng(1)
    n = 20000
    a = rng.integers(0, 2, size=n)
    h = rng.normal(size=n)
    c = 2.0 * h + 1.5 * a + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({'A': a, 'H': h, 'C': c})
    dag = bn.make_DAG([('A', 'C'), ('H', 'C')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df, methodtype='cg')


@pytest.fixture(scope='module')
def chain_model():
    """X ~ N(0,1); D | X ~ Bernoulli(sigmoid(2 X - 0.5)); Y | D ~ N(1 + 3 D, 0.5^2)."""
    rng = np.random.default_rng(2)
    n = 20000
    x = rng.normal(size=n)
    d = (rng.random(n) < sigmoid(2.0 * x - 0.5)).astype(int)
    y = 1.0 + 3.0 * d + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({'X': x, 'D': d, 'Y': y})
    dag = bn.make_DAG([('X', 'D'), ('D', 'Y')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df, methodtype='cg')


@pytest.fixture(scope='module')
def two_regime_model():
    """Z ~ Bernoulli(0.5); X ~ N(0,1); D | X, Z: logit = 2 X - 0.5 if Z == 0 else -2 X + 1."""
    rng = np.random.default_rng(3)
    n = 30000
    z = rng.integers(0, 2, size=n)
    x = rng.normal(size=n)
    logit = np.where(z == 0, 2.0 * x - 0.5, -2.0 * x + 1.0)
    d = (rng.random(n) < sigmoid(logit)).astype(int)
    df = pd.DataFrame({'Z': z, 'X': x, 'D': d})
    dag = bn.make_DAG([('Z', 'D'), ('X', 'D')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df, methodtype='cg')


# %% Parameter learning
def test_softmax_parameters_are_recovered(logistic_model):
    cpds = logistic_model['softmax_cpds']
    assert [c['variable'] for c in cpds] == ['D']
    assert cpds[0]['cont_parents'] == ['X'] and cpds[0]['disc_parents'] == []
    cfg = cpds[0]['configs'][()]
    # The softmax is only identified up to a shift: compare the logit of class 1 versus class 0.
    assert cfg['coef'][1, 0] - cfg['coef'][0, 0] == pytest.approx(2.0, abs=0.15)
    assert cfg['intercept'][1] - cfg['intercept'][0] == pytest.approx(-0.5, abs=0.1)


def test_softmax_has_one_regression_per_discrete_parent_configuration(two_regime_model):
    cfgs = two_regime_model['softmax_cpds'][0]['configs']
    assert set(cfgs) == {(0,), (1,)}
    slope = {k: cfgs[k]['coef'][1, 0] - cfgs[k]['coef'][0, 0] for k in cfgs}
    assert slope[(0,)] == pytest.approx(2.0, abs=0.2)
    assert slope[(1,)] == pytest.approx(-2.0, abs=0.2)


def test_no_softmax_key_without_cg():
    df = bn.fetch('sprinkler', as_dataframe=True)
    model = bn.parameter_learning.fit(bn.fetch('sprinkler', with_cpt=False), df)
    assert 'softmax_cpds' not in model


# %% Inference: discrete node with a continuous parent
def test_marginal_of_discrete_node_integrates_over_continuous_parent(logistic_model):
    truth = integrate.quad(lambda t: sigmoid(2 * t - 0.5) * norm.pdf(t), -10, 10)[0]
    q = query(logistic_model, ['D'])
    assert prob(q, 'D', 1) == pytest.approx(truth, abs=0.02)


def test_discrete_given_continuous_evidence(logistic_model):
    q = query(logistic_model, ['D'], evidence={'X': 2.0})
    assert prob(q, 'D', 1) == pytest.approx(sigmoid(2 * 2.0 - 0.5), abs=0.02)


def test_continuous_given_discrete_evidence_is_a_bayes_posterior(logistic_model):
    # E[X | D=1] = integral of t * sigmoid(2t - 0.5) * phi(t) dt / P(D=1)
    p1 = integrate.quad(lambda t: sigmoid(2 * t - 0.5) * norm.pdf(t), -10, 10)[0]
    mean = integrate.quad(lambda t: t * sigmoid(2 * t - 0.5) * norm.pdf(t), -10, 10)[0] / p1
    second = integrate.quad(lambda t: t * t * sigmoid(2 * t - 0.5) * norm.pdf(t), -10, 10)[0] / p1
    q = query(logistic_model, ['X'], evidence={'D': 1})
    assert q.means['X'] == pytest.approx(mean, abs=0.05)
    assert q.variances['X'] == pytest.approx(np.sqrt(second - mean ** 2), abs=0.05)
    # The evidence must move the estimate: this is what the old implementation could not do.
    assert q.means['X'] > 0.5


def test_softmax_uses_the_discrete_parent_configuration(two_regime_model):
    p_z0 = prob(query(two_regime_model, ['D'], evidence={'X': 1.0, 'Z': 0}), 'D', 1)
    p_z1 = prob(query(two_regime_model, ['D'], evidence={'X': 1.0, 'Z': 1}), 'D', 1)
    assert p_z0 == pytest.approx(sigmoid(2 * 1.0 - 0.5), abs=0.02)
    assert p_z1 == pytest.approx(sigmoid(-2 * 1.0 + 1.0), abs=0.02)


# %% Inference: continuous node with discrete and continuous parents (no softmax node)
def test_continuous_marginal_mixes_over_unobserved_parents(switching_model):
    """Previously NaN: the discrete parent A and the continuous parent H are both unobserved."""
    q = query(switching_model, ['C'])
    assert np.isfinite(q.means['C'])
    assert q.means['C'] == pytest.approx(0.75, abs=0.06)
    # Var(C) = 4 Var(H) + 0.25 + 1.5^2 Var(A) = 4 + 0.25 + 0.5625
    assert q.variances['C'] == pytest.approx(np.sqrt(4.8125), abs=0.06)


def test_discrete_parent_is_updated_by_continuous_child(switching_model):
    """P(A=1 | C=3): marginally C | A ~ N(1.5 A, 4.25), H integrated out. Previously returned the prior 0.5."""
    like = {a: norm.pdf(3.0, loc=1.5 * a, scale=np.sqrt(4.25)) for a in (0, 1)}
    truth = like[1] / (like[0] + like[1])
    q = query(switching_model, ['A'], evidence={'C': 3.0})
    assert prob(q, 'A', 1) == pytest.approx(truth, abs=0.02)
    assert abs(prob(q, 'A', 1) - 0.5) > 0.1


def test_continuous_parent_is_updated_by_continuous_child(switching_model):
    """H | C=3, A=1 is Gaussian with precision 1 + 4/0.25 and mean 8 (C - 1.5 A) / 17. Previously the prior."""
    q = query(switching_model, ['H'], evidence={'C': 3.0, 'A': 1})
    assert q.means['H'] == pytest.approx(8 * (3.0 - 1.5) / 17, abs=0.03)
    assert q.variances['H'] == pytest.approx(1 / np.sqrt(17), abs=0.03)


# %% Inference: chain through a softmax node
def test_chain_mixes_over_the_softmax_node(chain_model):
    """Y | X=2 is a two-component mixture weighted by P(D | X=2)."""
    p = sigmoid(2 * 2.0 - 0.5)
    mean = (1 - p) * 1.0 + p * 4.0
    var = 0.25 + p * (1 - p) * 9.0
    q = query(chain_model, ['Y'], evidence={'X': 2.0})
    assert q.means['Y'] == pytest.approx(mean, abs=0.05)
    assert q.variances['Y'] == pytest.approx(np.sqrt(var), abs=0.05)


def test_mixed_query_returns_both_parts(chain_model):
    q = query(chain_model, ['D', 'Y'], evidence={'X': 2.0})
    assert set(q) >= {'discrete', 'continuous', 'ess'}
    assert prob(q['discrete'], 'D', 1) == pytest.approx(sigmoid(2 * 2.0 - 0.5), abs=0.02)
    assert 'Y' in q['continuous'].means


# %% do versus evidence
def test_do_cuts_incoming_edges_but_evidence_does_not(logistic_model):
    seen = query(logistic_model, ['X'], evidence={'D': 1})
    done = query(logistic_model, ['X'], do={'D': 1})
    # Intervening on D says nothing about its parent X: X keeps its N(0,1) distribution.
    assert done.means['X'] == pytest.approx(0.0, abs=0.03)
    assert done.variances['X'] == pytest.approx(1.0, abs=0.03)
    assert seen.means['X'] - done.means['X'] > 0.5


# %% Exact path and output compatibility
def test_discrete_only_query_without_softmax_stays_exact():
    rng = np.random.default_rng(4)
    n = 2000
    fail = rng.integers(0, 2, size=n)
    torque = rng.normal(size=n) + fail * 2.0
    df = pd.DataFrame({'fail': fail, 'torque': torque})
    dag = bn.make_DAG([('fail', 'torque')], checkmodel=False)
    model = bn.parameter_learning.fit(dag, df, methodtype='cg')
    assert not model['softmax_cpds']
    q = bn.inference.fit(model, variables=['fail'], to_df=False)
    assert 'DiscreteFactor' in str(type(q))
    assert not hasattr(q, 'ess')  # Variable Elimination, not sampling
    assert prob(q, 'fail', 1) == pytest.approx(df['fail'].mean(), abs=0.01)


def test_discrete_query_has_the_same_output_as_variable_elimination(logistic_model):
    q = bn.inference.fit(logistic_model, variables=['D'], evidence={'X': 0.0}, n_samples=2000, seed=SEED)
    assert 'DiscreteFactor' in str(type(q))
    assert list(q.df.columns) == ['D', 'p']
    assert q.df['p'].sum() == pytest.approx(1.0)
    assert q.text is not None
    assert q.ess > 0


def test_query_is_reproducible_with_a_seed(logistic_model):
    a = query(logistic_model, ['X'], evidence={'D': 1})
    b = query(logistic_model, ['X'], evidence={'D': 1})
    assert a.means['X'] == b.means['X']


def test_invalid_evidence_state_raises(logistic_model):
    with pytest.raises(ValueError, match='not a valid state'):
        query(logistic_model, ['X'], evidence={'D': 7})


def test_unknown_variable_raises(logistic_model):
    with pytest.raises(Exception, match='should match names'):
        query(logistic_model, ['X'], evidence={'nope': 1})


def test_evidence_with_zero_likelihood_raises(logistic_model):
    # A softmax class that never occurs has probability ~1e-13, but a hard zero must be reported clearly.
    with pytest.raises(ValueError, match='zero likelihood'):
        bn.hybrid.likelihood_weighting(
            {**logistic_model, 'softmax_cpds': [_zero_class_softmax(logistic_model['softmax_cpds'][0])]},
            n=100, evidence={'D': 1}, seed=SEED)


def _zero_class_softmax(local):
    """Copy of a softmax node where class 1 has probability exactly 0."""
    cfg = local['configs'][()]
    coef = np.array(cfg['coef'])
    intercept = np.array(cfg['intercept'])
    coef[1] = 0.0
    intercept[1] = -np.inf
    return {**local, 'configs': {(): {**cfg, 'coef': coef, 'intercept': intercept}}}


# %% Sampling
def test_sampling_conditions_on_discrete_evidence(logistic_model):
    df = bn.sampling(logistic_model, n=4000, evidence={'D': 1}, seed=1)
    assert (df['D'] == 1).all()
    assert df['X'].mean() == pytest.approx(0.70, abs=0.1)


def test_sampling_conditions_on_continuous_evidence(logistic_model):
    df = bn.sampling(logistic_model, n=4000, evidence={'X': 2.0}, seed=1)
    assert (df['X'] == 2.0).all()
    assert df['D'].mean() == pytest.approx(sigmoid(3.5), abs=0.03)


def test_sampling_do_does_not_condition(logistic_model):
    df = bn.sampling(logistic_model, n=4000, do={'D': 1}, seed=1)
    assert (df['D'] == 1).all()
    assert df['X'].mean() == pytest.approx(0.0, abs=0.06)


def test_sampling_without_evidence_reproduces_the_joint(chain_model):
    df = bn.sampling(chain_model, n=20000, seed=1)
    assert df['D'].mean() == pytest.approx(
        integrate.quad(lambda t: sigmoid(2 * t - 0.5) * norm.pdf(t), -10, 10)[0], abs=0.02)
    assert df.loc[df['D'] == 1, 'Y'].mean() == pytest.approx(4.0, abs=0.05)
    assert df.loc[df['D'] == 0, 'Y'].mean() == pytest.approx(1.0, abs=0.05)
