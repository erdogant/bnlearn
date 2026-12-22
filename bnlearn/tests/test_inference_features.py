"""Uncertainty of continuous queries, event probabilities, continuous prediction, counterfactuals and d-separation.

Expected values are derived analytically or from the multivariate normal distribution, not from the implementation.
"""
import networkx as nx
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


# %% Fixtures
@pytest.fixture(scope='module')
def df_lg():
    """X -> M -> Y and X -> Y, with M on a much larger scale than X and Y."""
    rng = np.random.default_rng(0)
    x = rng.normal(2, 1, size=2000)
    m = 1000 * x + rng.normal(scale=500, size=2000)
    y = 3 - 2 * x + 0.004 * m + rng.normal(scale=0.5, size=2000)
    return pd.DataFrame({'X': x, 'M': m, 'Y': y})


@pytest.fixture(scope='module')
def lg_model(df_lg):
    dag = bn.make_DAG([('X', 'M'), ('X', 'Y'), ('M', 'Y')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df_lg, methodtype='linear-gaussian')


@pytest.fixture(scope='module')
def lg_params(lg_model):
    """(coefficients, std) per node with coefficients {'intercept': b0, parent: b}."""
    out = {}
    for cpd in lg_model['model'].get_cpds():
        out[cpd.variable] = (dict(zip(['intercept'] + list(cpd.evidence), np.ravel(cpd.beta))), float(cpd.std))
    return out


@pytest.fixture(scope='module')
def df_cg():
    """A ~ Bernoulli(0.5); H ~ N(0,1); C = 2 H + 1.5 A + noise; D | C ~ Bernoulli(sigmoid(C)). The noise of C has std 0.5 + 0.5 A."""
    rng = np.random.default_rng(1)
    n = 5000
    a = rng.integers(0, 2, size=n)
    h = rng.normal(size=n)
    c = 2.0 * h + 1.5 * a + rng.normal(scale=0.5 + 0.5 * a, size=n)
    return pd.DataFrame({'A': a, 'H': h, 'C': c, 'D': (rng.random(n) < sigmoid(c)).astype(int)})


@pytest.fixture(scope='module')
def cg_model(df_cg):
    dag = bn.make_DAG([('A', 'C'), ('H', 'C')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df_cg[['A', 'H', 'C']], methodtype='cg')


@pytest.fixture(scope='module')
def softmax_model(df_cg):
    dag = bn.make_DAG([('A', 'C'), ('H', 'C'), ('C', 'D')], checkmodel=False)
    return bn.parameter_learning.fit(dag, df_cg, methodtype='cg')


@pytest.fixture(scope='module')
def sprinkler():
    return bn.fetch('sprinkler')


def joint_normal(model):
    """Mean and covariance of a linear-Gaussian model as computed by pgmpy."""
    mean, cov = model['model'].to_joint_gaussian()
    order = list(nx.topological_sort(model['model']))
    return pd.Series(mean, index=order), pd.DataFrame(cov, index=order, columns=order)


# %% Uncertainty of continuous queries
def test_lg_query_returns_conditional_mean_std_and_interval(lg_model):
    mean, cov = joint_normal(lg_model)
    q = bn.inference.fit(lg_model, variables=['X', 'M'], evidence={'Y': 4.0})
    for v in ['X', 'M']:
        gain = cov.loc[v, 'Y'] / cov.loc['Y', 'Y']
        std = np.sqrt(cov.loc[v, v] - gain * cov.loc['Y', v])
        assert q.means[v] == pytest.approx(mean[v] + gain * (4.0 - mean['Y']), rel=1e-3)
        assert q.stds[v] == pytest.approx(std, rel=1e-3)
        assert q.lower[v] == pytest.approx(q.means[v] - 1.959964 * q.stds[v])
        assert q.upper[v] == pytest.approx(q.means[v] + 1.959964 * q.stds[v])
    assert list(q.df.columns) == ['variable', 'mean', 'std', 'lower', 'upper']


def test_lg_query_given_all_parents_has_the_residual_std(lg_model, lg_params):
    beta, std = lg_params['Y']
    q = bn.inference.fit(lg_model, variables=['Y', 'X'], evidence={'X': 1.0, 'M': 500.0})
    assert q.means['Y'] == pytest.approx(beta['intercept'] + beta['X'] + 500 * beta['M'])
    assert q.stds['Y'] == pytest.approx(std)
    assert (q.means['X'], q.stds['X']) == (pytest.approx(1.0), pytest.approx(0.0, abs=1e-6))


def test_lg_do_cuts_the_incoming_edges(lg_model, lg_params):
    q = bn.inference.fit(lg_model, variables=['X', 'M'], do={'M': 0.0})
    assert q.means['X'] == pytest.approx(lg_params['X'][0]['intercept'])
    assert q.stds['X'] == pytest.approx(lg_params['X'][1])
    assert (q.means['M'], q.stds['M']) == (0.0, 0.0)


def test_cg_query_interval_follows_the_mixture(cg_model):
    # Without evidence C is a mixture of N(0, 4 + 0.25) and N(1.5, 4 + 1)
    q = bn.inference.fit(cg_model, variables=['C'], n_samples=N_SAMPLES, seed=SEED)

    def cdf(x):
        return 0.5 * norm.cdf(x, 0, np.sqrt(4.25)) + 0.5 * norm.cdf(x, 1.5, np.sqrt(5))
    assert cdf(q.lower['C']) == pytest.approx(0.025, abs=0.01)
    assert cdf(q.upper['C']) == pytest.approx(0.975, abs=0.01)
    assert q.stds['C'] == pytest.approx(np.sqrt(4.25 / 2 + 5 / 2 + 0.75 ** 2), abs=0.08)


# %% Probability of an event or range
def test_probability_discrete_is_exact(sprinkler):
    prob = bn.inference.probability
    assert prob(sprinkler, {'Wet_Grass': 1}, evidence={'Sprinkler': 1}) == pytest.approx(0.927)
    assert prob(sprinkler, {'Wet_Grass': 1}, do={'Sprinkler': 1}) == pytest.approx(0.945)
    assert prob(sprinkler, {'Wet_Grass': 1, 'Rain': 0}, evidence={'Sprinkler': 1}) == pytest.approx(0.63)
    assert prob(sprinkler, {'Rain': [0, 1], 'Wet_Grass': 1}, evidence={'Sprinkler': 1}) == pytest.approx(0.927)
    assert prob(sprinkler, {'Rain': ('>=', 1)}) == pytest.approx(0.5)


def test_probability_linear_gaussian(lg_model):
    mean, cov = joint_normal(lg_model)
    prob = bn.inference.probability
    assert prob(lg_model, {'Y': ('>', 4)}) == pytest.approx(norm.sf(4, mean['Y'], np.sqrt(cov.loc['Y', 'Y'])), abs=1e-3)
    q = bn.inference.fit(lg_model, variables=['Y'], evidence={'X': 2.0})
    m, s = q.means['Y'], q.stds['Y']
    assert prob(lg_model, {'Y': (5, 8)}, evidence={'X': 2.0}) == pytest.approx(norm.cdf(8, m, s) - norm.cdf(5, m, s))
    assert prob(lg_model, {'Y': ('<=', m + 30 * s)}, evidence={'X': 2.0}) == 1.0
    assert prob(lg_model, {'Y': ('>', m + 10 * s)}, evidence={'X': 2.0}) == pytest.approx(norm.sf(10), rel=1e-6)
    # Several variables: compare with a large sample from the same normal distribution
    x = np.random.default_rng(3).multivariate_normal(mean, cov, size=400000)
    x = pd.DataFrame(x, columns=mean.index)
    expected = ((x['X'] > 2) & (x['Y'].between(5, 8)) & (x['M'] < 3000)).mean()
    p = prob(lg_model, {'X': ('>', 2), 'Y': (5, 8), 'M': ('<', 3000)}, seed=0)
    assert p == pytest.approx(expected, abs=0.004)


def test_probability_mixed(cg_model, softmax_model):
    prob = bn.inference.probability
    kwargs = {'n_samples': N_SAMPLES, 'seed': SEED}
    assert prob(cg_model, {'C': ('>', 2)}, evidence={'A': 1, 'H': 0.0}, **kwargs) == pytest.approx(norm.sf(2, 1.5, 1), abs=0.03)
    expected = 0.5 * norm.sf(2, 1.5, np.sqrt(5))
    assert prob(cg_model, {'C': ('>', 2), 'A': 1}, **kwargs) == pytest.approx(expected, abs=0.02)
    # Discrete target with continuous evidence
    assert prob(softmax_model, {'D': 1}, evidence={'C': 1.0}, **kwargs) == pytest.approx(sigmoid(1.0), abs=0.03)
    # Only discrete nodes, no continuous parents: exact, so no seed is needed
    assert prob(cg_model, {'A': 1}) == prob(cg_model, {'A': 1})


@pytest.mark.parametrize('event', [{}, {'Y': 5}, {'Y': ('=', 5)}, {'Y': (8, 5)}, {'Y': [1, 2]}])
def test_probability_rejects_invalid_events(lg_model, event):
    with pytest.raises(ValueError):
        bn.inference.probability(lg_model, event)


def test_probability_rejects_unknown_states_and_fixed_variables(sprinkler, cg_model):
    with pytest.raises(ValueError, match='Valid states'):
        bn.inference.probability(sprinkler, {'Rain': 2})
    with pytest.raises(ValueError, match='both'):
        bn.inference.probability(sprinkler, {'Rain': 1}, evidence={'Rain': 1})
    with pytest.raises(ValueError, match='continuous'):
        bn.inference.probability(cg_model, {'C': 2.0})


# %% Predict a continuous variable for every row
def test_predict_linear_gaussian_equals_single_queries(lg_model, df_lg):
    out = bn.predict(lg_model, df_lg.head(5), variables='X')
    assert list(out.columns) == ['X', 'X_std']
    for i in range(5):
        q = bn.inference.fit(lg_model, variables=['X'], evidence=df_lg.loc[i, ['M', 'Y']].to_dict())
        assert out.loc[i, 'X'] == pytest.approx(q.means['X'])
        assert out.loc[i, 'X_std'] == pytest.approx(q.stds['X'])


def test_predict_linear_gaussian_is_calibrated(lg_model, df_lg):
    out = bn.predict(lg_model, df_lg[['X', 'Y']], variables=['M'])
    z = (df_lg['M'] - out['M']) / out['M_std']
    assert z.mean() == pytest.approx(0, abs=0.07)
    assert z.std() == pytest.approx(1, abs=0.05)
    assert bn.predict(lg_model, df_lg[['X', 'Y']].head(2), variables=['M'], to_df=False)[1]['M'] == out['M'][1]


def test_predict_mixed_uses_the_regime_of_every_row(cg_model, df_cg):
    df = df_cg[['A', 'H', 'C']]
    out = bn.predict(cg_model, df, variables=['C'])
    np.testing.assert_allclose(out['C'], 2 * df['H'] + 1.5 * df['A'], atol=0.1, rtol=0.03)
    np.testing.assert_allclose(out['C_std'], 0.5 + 0.5 * df['A'], atol=0.03)
    # Against the edge: H given C and A. Posterior precision is 1 + 4 / std^2.
    out = bn.predict(cg_model, df, variables=['H'])
    var = 1 / (1 + 4 / (0.5 + 0.5 * df['A']) ** 2)
    np.testing.assert_allclose(out['H_std'], np.sqrt(var), atol=0.02)
    np.testing.assert_allclose(out['H'], var * 2 * (df['C'] - 1.5 * df['A']) / (0.5 + 0.5 * df['A']) ** 2, atol=0.12)


def test_predict_mixed_without_closed_form(softmax_model, cg_model, df_cg):
    # C is a parent of the discrete node D: posterior is proportional to N(c; 2h + 1.5a, std) * P(D | c)
    row = pd.DataFrame({'A': [0], 'H': [0.0], 'D': [1]})
    out = bn.predict(softmax_model, row, variables=['C'], n_samples=N_SAMPLES, seed=SEED)
    dens = lambda c: norm.pdf(c, 0, 0.5) * sigmoid(c)
    expected = integrate.quad(lambda c: c * dens(c), -5, 5)[0] / integrate.quad(dens, -5, 5)[0]
    assert out.loc[0, 'C'] == pytest.approx(expected, abs=0.06)
    # Discrete and continuous targets together
    out = bn.predict(cg_model, df_cg[['H']].head(3), variables=['A', 'C'], seed=SEED)
    assert list(out.columns) == ['A', 'p', 'C', 'C_std']
    assert len(out) == 3


def test_predict_continuous_rejects_missing_values_and_unknown_columns(lg_model):
    with pytest.raises(ValueError, match='missing'):
        bn.predict(lg_model, pd.DataFrame({'X': [1.0, np.nan]}), variables=['Y'])
    with pytest.raises(Exception, match='evidence'):
        bn.predict(lg_model, pd.DataFrame({'Z': [1.0]}), variables=['Y'])


# %% Counterfactuals
def test_counterfactual_linear_gaussian_keeps_the_residual(lg_model, lg_params):
    # Everything is observed, so the noise of the case is known and the answer has no uncertainty.
    beta_m, beta_y = lg_params['M'][0], lg_params['Y'][0]
    seen = {'X': 1.0, 'M': 1500.0, 'Y': 9.0}
    q = bn.inference.counterfactual(lg_model, variables=['Y', 'X'], evidence=seen, do={'X': 2.0})
    assert q.means['Y'] == pytest.approx(9.0 + beta_y['X'] + beta_y['M'] * beta_m['X'])
    assert q.stds['Y'] == pytest.approx(0, abs=1e-5)
    assert q.means['X'] == 2.0


def test_counterfactual_linear_gaussian_partial_evidence(lg_model, lg_params):
    # Only X and Y are observed. Both unknown noise terms (M and Y) share the residual of Y.
    (beta_m, sd_m), (beta_y, sd_y) = lg_params['M'], lg_params['Y']
    q = bn.inference.counterfactual(lg_model, variables=['Y'], evidence={'X': 1.0, 'Y': 9.0}, do={'M': 0.0})
    b = beta_y['M']
    resid = 9.0 - (beta_y['intercept'] + beta_y['X'] + b * (beta_m['intercept'] + beta_m['X']))
    total = b ** 2 * sd_m ** 2 + sd_y ** 2
    assert q.means['Y'] == pytest.approx(beta_y['intercept'] + beta_y['X'] + resid * sd_y ** 2 / total)
    assert q.stds['Y'] == pytest.approx(np.sqrt(sd_y ** 2 * (1 - sd_y ** 2 / total)))


def test_counterfactual_binary_follows_monotonicity(sprinkler):
    # Rain=0 observed. P(wet | sprinkler on)=0.9, P(wet | sprinkler off)=0. Not wet with the sprinkler on.
    def wet(evidence, do):
        q = bn.inference.counterfactual(sprinkler, ['Wet_Grass'], evidence=evidence, do=do, n_samples=N_SAMPLES, seed=SEED)
        return q.df.set_index('Wet_Grass')['p'][1]
    assert wet({'Rain': 0, 'Sprinkler': 1, 'Wet_Grass': 1}, {'Sprinkler': 0}) == 0
    # P(wet | sprinkler on, rain)=0.99 and P(wet | sprinkler on, no rain)=0.9.
    # The grass was dry in spite of the sprinkler (0.1). It becomes wet with rain in 0.09 of these 0.1.
    assert wet({'Rain': 0, 'Sprinkler': 1, 'Wet_Grass': 0}, {'Rain': 1}) == pytest.approx(0.9, abs=0.01)
    # It was wet already, and rain makes wet grass more likely: it stays wet.
    assert wet({'Rain': 0, 'Sprinkler': 1, 'Wet_Grass': 1}, {'Rain': 1}) == pytest.approx(1)
    # Wet with rain; without rain it stays wet in 0.9 / 0.99
    assert wet({'Rain': 1, 'Sprinkler': 1, 'Wet_Grass': 1}, {'Rain': 0}) == pytest.approx(0.9 / 0.99, abs=0.01)


def test_counterfactual_multistate_averages_to_the_intervention():
    # Without evidence, the counterfactual distribution must be equal to the interventional distribution.
    from pgmpy.factors.discrete import TabularCPD
    cpds = [TabularCPD('A', 2, [[0.3], [0.7]]),
            TabularCPD('B', 3, [[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]], evidence=['A'], evidence_card=[2])]
    model = bn.make_DAG([('A', 'B')], CPD=cpds)
    q = bn.inference.counterfactual(model, ['B'], evidence={}, do={'A': 0}, n_samples=N_SAMPLES, seed=SEED)
    np.testing.assert_allclose(q.df['p'], [0.6, 0.3, 0.1], atol=0.015)
    # B=2 was observed under A=1. do(A=1) changes nothing.
    q = bn.inference.counterfactual(model, ['B'], evidence={'A': 1, 'B': 2}, do={'A': 1}, n_samples=1000, seed=SEED)
    np.testing.assert_allclose(q.df['p'], [0, 0, 1])


def test_counterfactual_mixed(cg_model, softmax_model):
    # A=0: C = 2H + 0.5 e. Under A=1: C = 2H + 1.5 + 1.0 e. Observed H=1, C=2.5 gives e=1, so C becomes 4.5.
    q = bn.inference.counterfactual(cg_model, 'C', evidence={'A': 0, 'H': 1.0, 'C': 2.5}, do={'A': 1}, n_samples=1000, seed=SEED)
    assert q.means['C'] == pytest.approx(4.5, abs=0.15)
    assert q.stds['C'] == pytest.approx(0, abs=1e-6)
    # Discrete node below a continuous one: D=1 at C=0 (p=0.5) stays 1 with probability p'/p for a lower C
    q = bn.inference.counterfactual(softmax_model, 'D', evidence={'C': 0.0, 'D': 1}, do={'C': -1.0}, n_samples=N_SAMPLES, seed=SEED)
    assert q.df.set_index('D')['p'][1] == pytest.approx(sigmoid(-1) / 0.5, abs=0.05)


def test_counterfactual_requires_do_and_known_names(sprinkler):
    with pytest.raises(ValueError, match='do'):
        bn.inference.counterfactual(sprinkler, ['Rain'], evidence={'Cloudy': 1}, do={})
    with pytest.raises(Exception, match='should match names'):
        bn.inference.counterfactual(sprinkler, ['Rain'], evidence={'Cloudy': 1}, do={'cloudy': 0})


# %% d-separation
def test_dsep_sprinkler(sprinkler):
    dsep = bn.inference.dsep
    assert not dsep(sprinkler, 'Sprinkler', 'Rain')
    assert dsep(sprinkler, 'Sprinkler', 'Rain', evidence='Cloudy')
    assert not dsep(sprinkler, 'Sprinkler', 'Rain', evidence=['Cloudy', 'Wet_Grass'])
    assert dsep(sprinkler, 'Cloudy', 'Wet_Grass', evidence=['Sprinkler', 'Rain'])


def test_dsep_continuous_and_mixed_models(lg_model, cg_model, softmax_model):
    # The adjacency matrix of a continuous model holds coefficients, here with a negative one (X -> Y)
    assert lg_model['adjmat'].loc['X', 'Y'] < 0
    assert not bn.inference.dsep(lg_model, 'X', 'Y', evidence='M')
    assert bn.inference.dsep(cg_model, 'A', 'H')
    assert not bn.inference.dsep(cg_model, 'A', 'H', evidence='C')
    assert bn.inference.dsep(softmax_model, 'A', 'D', evidence=['C'])


def test_dsep_rejects_invalid_nodes(sprinkler):
    with pytest.raises(ValueError, match='not in the model'):
        bn.inference.dsep(sprinkler, 'rain', 'Cloudy')
    with pytest.raises(ValueError, match='different'):
        bn.inference.dsep(sprinkler, 'Rain', 'Cloudy', evidence='Rain')
