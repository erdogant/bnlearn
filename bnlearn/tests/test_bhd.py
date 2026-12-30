"""Tests for the Bayesian Hierarchical Dirichlet score (scoretype='bhd')."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scipy.special import gammaln

import bnlearn as bn
import bnlearn.structure_learning as sl
from bnlearn.structure_learning import BHD, SetScoringType, _bhd_kappa


@pytest.fixture(scope='module')
def hospitals():
    """Smoker -> Cough -> Xray in every hospital, with different probabilities. Age is independent of all within a hospital."""
    rng = np.random.default_rng(0)
    out = []
    for i in range(6):
        n = 300
        p_smoker, p_age, p_cough, p_xray = rng.random(), rng.random(), rng.dirichlet([1, 1], 2)[:, 0], rng.dirichlet([1, 1], 2)[:, 0]
        smoker = (rng.random(n) < p_smoker).astype(int)
        cough = (rng.random(n) < p_cough[smoker]).astype(int)
        xray = (rng.random(n) < p_xray[cough]).astype(int)
        age = np.where(rng.random(n) < p_age, 'old', 'young')
        out.append(pd.DataFrame({'Smoker': smoker, 'Cough': cough, 'Xray': xray, 'Age': age, 'hospital': 'h%d' % i}))
    return pd.concat(out, ignore_index=True)


def _undirected(edges):
    return {frozenset(edge) for edge in edges}


TRUE = _undirected([('Smoker', 'Cough'), ('Cough', 'Xray')])

# Rows: 3 states of the parent x 2 states of the variable. Columns: 3 data sets. The fourth combination does not occur.
COUNTS = np.array([[12, 3, 0], [5, 9, 2], [1, 14, 3], [0, 0, 0], [7, 2, 20], [4, 0, 11]])


# bn.fit(dag, data, method='hdir', alpha0=1, group='G') in R, bnlearn 4.9.3: P(X=1 | parent, data set).
# The tolerance in R is set to 1e-15 for these values, because by default it stops at a difference of 1e-4.
# R divides its iss by the number of data sets, so that iss=3 and iss=15 in R are iss=1 and iss=5 here.
@pytest.mark.parametrize('iss, expected', [
    (1, [[0.300032444958, 0.745010997707, 0.935694289415], [0.051407797814, 0.004557231355, 0.019913048264], [0.365132451966, 0.064576411076, 0.355486254491]]),
    (5, [[0.32230337452, 0.72975727761, 0.80864402911], [0.09810685757, 0.01395794415, 0.05089851173], [0.36328800188, 0.18389327907, 0.35525208178]]),
])
def test_kappa_equals_r(iss, expected):
    observed = COUNTS.sum(axis=1) > 0
    kappa = np.empty(6)
    kappa[observed], kappa[~observed] = _bhd_kappa(COUNTS[observed], 6, iss, 1)
    assert np.isclose(kappa.sum(), 1)
    posterior = (iss * kappa[:, None] + COUNTS).reshape(3, 2, 3)
    np.testing.assert_allclose(posterior[:, 1] / posterior.sum(axis=1), expected, atol=1e-6)


def test_kappa_empty_cells_together():
    # Estimating the combinations that do not occur together gives the same result as one by one
    observed = COUNTS[COUNTS.sum(axis=1) > 0]
    kappa, kappa_empty = _bhd_kappa(observed, 12, 1, 1)
    separate, _ = _bhd_kappa(np.vstack([observed, np.zeros((7, 3))]), 12, 1, 1)
    np.testing.assert_allclose(separate, np.append(kappa, [kappa_empty] * 7), atol=1e-5)


@pytest.mark.parametrize('iss, alpha0, n_cells', [(1, 1, 5), (1, 1, 8), (10, 0.5, 8)])
def test_gradient(monkeypatch, iss, alpha0, n_cells):
    captured = {}
    minimize = sl.minimize

    def spy(fun, start, **kwargs):
        captured.update(fun=fun, start=start)
        return minimize(fun, start, **kwargs)
    monkeypatch.setattr(sl, 'minimize', spy)
    _bhd_kappa(COUNTS[COUNTS.sum(axis=1) > 0], n_cells, iss, alpha0)
    fun, start = captured['fun'], captured['start']
    for x in (start, start + np.linspace(-1, 1, len(start))):
        assert check_grad(lambda p: fun(p)[0], lambda p: fun(p)[1], x) < 1e-3


def test_score_equals_definition():
    parent, state, group = np.unravel_index(np.repeat(np.arange(18), COUNTS.ravel()), (3, 2, 3))
    df = pd.DataFrame({'P': parent, 'X': state, 'G': group})
    observed = COUNTS.sum(axis=1) > 0
    kappa = np.empty(6)
    kappa[observed], kappa[~observed] = _bhd_kappa(COUNTS[observed], 6, 2, 1)
    expected = 0
    for f in range(3):
        for j in range(3):
            a, n = 2 * kappa[2 * j:2 * j + 2], COUNTS[2 * j:2 * j + 2, f]
            expected += gammaln(a.sum()) - gammaln(a.sum() + n.sum()) + np.sum(gammaln(a + n) - gammaln(a))
    scorer, name = SetScoringType(df, 'bhd', group='G', iss=2)
    assert name == 'bhd' and list(scorer.data.columns) == ['P', 'X']
    assert np.isclose(scorer.local_score('X', ('P',)), expected)
    # The group as values, with other labels and another order of the rows
    shuffled = df.sample(frac=1, random_state=1)
    other = BHD(shuffled[['P', 'X']], group=shuffled['G'].map({0: 'c', 1: 'a', 2: 'b'}), iss=2)
    assert np.isclose(other.local_score('X', ('P',)), expected)


def test_parent_configuration_not_in_data(hospitals):
    df = hospitals[~((hospitals['Smoker'] == 1) & (hospitals['Age'] == 'old'))]
    scorer = BHD(df, group='hospital')
    assert np.isfinite(scorer.local_score('Cough', ('Smoker', 'Age')))
    assert np.isclose(scorer.local_score('Cough', ('Smoker', 'Age')), scorer.local_score('Cough', ('Age', 'Smoker')))


@pytest.mark.parametrize('methodtype', ['hc', 'tabu', 'ex'])
def test_learn_structure(hospitals, methodtype):
    columns = list(hospitals.columns)
    model = bn.structure_learning.fit(hospitals, methodtype=methodtype, scoretype='bhd', group='hospital')
    assert _undirected(model['model_edges']) == TRUE
    assert set(model['adjmat'].columns) == {'Smoker', 'Cough', 'Xray', 'Age'}
    assert model['config']['group'] == 'hospital'
    assert list(hospitals.columns) == columns


def test_pooled_data_has_false_edges(hospitals):
    # The differences between the hospitals look like relations between the variables when the data is combined
    model = bn.structure_learning.fit(hospitals.drop(columns='hospital'), scoretype='bdeu')
    assert _undirected(model['model_edges']) - TRUE


def test_other_functions(hospitals):
    model = bn.structure_learning.fit(hospitals, scoretype='bhd', group='hospital')
    # The group of structure learning is used, unless another is set
    score = bn.structure_scores(model, hospitals, scoring_method=['bhd', 'bic', 'ebic'])
    assert set(score) == {'bhd', 'bic', 'ebic'}
    assert np.isclose(score['bhd'], bn.structure_scores(model['model'], hospitals, scoring_method='bhd', group='hospital')['bhd'])
    assert score['bhd'] != bn.structure_scores(model, hospitals, scoring_method='bhd', iss=5)['bhd']
    assert (bn.arc_strength(model, hospitals, test='bhd')['arc_strength']['bhd'] > 0).all()

    fitted = bn.parameter_learning.fit(model, hospitals)
    assert np.isclose(score['bhd'], bn.structure_scores(fitted, hospitals, scoring_method='bhd', group='hospital')['bhd'])
    assert len(bn.arc_strength(fitted, hospitals, test='bhd', group='hospital')['arc_strength']) == 2

    strength = bn.boot_strength(hospitals, n_boot=3, scoretype='bhd', group='hospital', seed=1)
    assert 'hospital' not in set(strength['source'])
    assert np.isfinite(bn.cross_validate(hospitals, k=3, scoretype='bhd', group='hospital', seed=1)['loss'])


def test_errors(hospitals):
    fit = bn.structure_learning.fit
    with pytest.raises(ValueError, match='require each other'): fit(hospitals, scoretype='bhd')
    with pytest.raises(ValueError, match='require each other'): fit(hospitals, scoretype='bic', group='hospital')
    with pytest.raises(ValueError, match='not a column'): fit(hospitals, scoretype='bhd', group='city')
    with pytest.raises(ValueError, match='does not search with a score'): fit(hospitals, methodtype='pc', scoretype='bhd', group='hospital')
    with pytest.raises(ValueError, match='skeleton'): fit(hospitals, methodtype='mmhc', scoretype='bhd', group='hospital')
    with pytest.raises(ValueError, match='requires group'): bn.structure_scores(bn.make_DAG([('Smoker', 'Cough')]), hospitals, scoring_method='bhd')
    with pytest.raises(ValueError, match='structural_em'): bn.structural_em(hospitals, scoretype='bhd', group='hospital')
    with pytest.raises(ValueError, match='one value for every row'): BHD(hospitals[['Smoker', 'Cough']], group=[1, 2])
    with pytest.raises(ValueError, match='missing'): BHD(hospitals[['Smoker', 'Cough']], group=hospitals['hospital'].where(hospitals['hospital'] != 'h1'))
    with pytest.raises(ValueError, match='iss'): BHD(hospitals, group='hospital', iss=0)
