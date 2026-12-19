"""Regression test: do() on a linear-Gaussian model must cut incoming edges (bnlearn inference)."""
import numpy as np
import pandas as pd
import bnlearn as bn


def test_linear_gaussian_do_differs_from_evidence():
    rng = np.random.default_rng(0)
    n = 5000
    A = rng.normal(size=n)
    B = 0.8 * A + 0.6 * rng.normal(size=n)
    C = 0.7 * B + 0.6 * rng.normal(size=n)
    df = pd.DataFrame({'A': A, 'B': B, 'C': C})
    model = bn.parameter_learning.fit(bn.make_DAG([('A', 'B'), ('B', 'C')]), df, methodtype='lg')

    seen = bn.inference.fit(model, variables=['A'], evidence={'B': 1.0}, to_df=False).means['A']
    done = bn.inference.fit(model, variables=['A'], do={'B': 1.0}, to_df=False).means['A']
    child = bn.inference.fit(model, variables=['C'], do={'B': 1.0}, to_df=False).means['C']

    assert abs(seen - 0.8) < 0.1      # observing B moves its ancestor A
    assert abs(done - 0.0) < 0.1      # setting B leaves A at its marginal mean
    assert abs(child - 0.7) < 0.1     # the child follows the set value
