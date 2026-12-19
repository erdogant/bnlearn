"""Regression test: bn.sampling(seed=...) must be reproducible for discrete networks."""
import numpy as np
import bnlearn as bn


def test_forward_seed():
    m = bn.fetch('sprinkler')
    assert bn.sampling(m, n=500, seed=12).equals(bn.sampling(m, n=500, seed=12))
    assert not bn.sampling(m, n=500, seed=12).equals(bn.sampling(m, n=500, seed=13))


def test_rejection_seed():
    m = bn.fetch('sprinkler')
    a = bn.sampling(m, n=300, seed=5, evidence={'Rain': 1})
    b = bn.sampling(m, n=300, seed=5, evidence={'Rain': 1})
    assert a.equals(b)


def test_gibbs_seed():
    m = bn.fetch('sprinkler')
    assert bn.sampling(m, n=300, seed=5, methodtype='gibbs').equals(bn.sampling(m, n=300, seed=5, methodtype='gibbs'))


def test_global_seed_still_works():
    m = bn.fetch('sprinkler')
    np.random.seed(3); a = bn.sampling(m, n=300)
    np.random.seed(3); b = bn.sampling(m, n=300)
    assert a.equals(b)


def test_linear_gaussian_seed():
    g = bn.fetch('garden')
    assert bn.sampling(g, n=200, seed=1).equals(bn.sampling(g, n=200, seed=1))
