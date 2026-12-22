# -*- coding: utf-8 -*-
"""
Bayesian Network inference example
==================================

Shows how to answer P(query | evidence) with bn.inference.fit.

Important
---------
* The model must already contain CPDs (from parameter_learning.fit, or from
  make_DAG which installs default uniform CPDs when CPD=None).
* Evidence keys must be variable names present in the model.
* Evidence values must be valid states for those variables.

Workflow
--------
1. Build a small DAG with default CPDs via make_DAG.
2. Query a marginal.
3. Query with evidence.
4. Optionally refit CPDs from sampled data and query again.
"""

import matplotlib
matplotlib.use('Agg')
import bnlearn as bn


# %% Network structure
edges = [
    ('A', 'C'),
    ('B', 'C'),
    ('C', 'D'),
]

# make_DAG installs default (uniform) TabularCPDs when CPD is omitted.
model = bn.make_DAG(edges)
print('[bnlearn] > Nodes:', list(model['model'].nodes()))
print('[bnlearn] > Edges:', list(model['model'].edges()))
print('[bnlearn] > CPDs:', len(model['model'].get_cpds()))


# %% Marginal query: P(D)
# Note: pass evidence={} for a pure marginal. evidence=None (or omitting it)
# raises AttributeError in current bnlearn (it calls evidence.keys()).
query = bn.inference.fit(
    model,
    variables=['D'],
    evidence={})
print('\nP(D):')
print(query.df)


# %% Conditional query: P(D | A=1)
query = bn.inference.fit(
    model,
    variables=['D'],
    evidence={'A': 1})
print('\nP(D | A=1):')
print(query.df)


# %% Conditional query: P(D | A=1, B=1)
query = bn.inference.fit(
    model,
    variables=['D'],
    evidence={'A': 1, 'B': 1})
print('\nP(D | A=1, B=1):')
print(query.df)


# %% Note
# To estimate CPDs from data instead of default uniforms:
#   df = bn.sampling(model, n=2000, methodtype='bayes')
#   model = bn.parameter_learning.fit(model, df, methodtype='bayes')
#   query = bn.inference.fit(model, variables=['D'], evidence={'A': 1})

# %% Continuous (linear-Gaussian) inference
import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
n = 300
x = rng.normal(size=n)
y = 1.5 * x + rng.normal(scale=0.4, size=n)
df_c = pd.DataFrame({'X': x, 'Y': y})
DAG_c = bn.structure_learning.fit(df_c, methodtype='hc', scoretype='bic-g')
model_c = bn.parameter_learning.fit(DAG_c, df_c, methodtype='linear-gaussian')
q_c = bn.inference.fit(model_c, variables=['Y'], evidence={'X': 0.0})
print('\nContinuous P-mean(Y | X=0):', getattr(q_c, 'means', q_c))
q_do = bn.inference.fit(model_c, variables=['Y'], do={'X': 1.0})
print('Continuous P-mean(Y | do(X=1)):', getattr(q_do, 'means', q_do))
print('Mean, std and 95% interval of Y | X=0:')
print(q_c.df)


# %% Probability of a range: P(Y > 1 | X=0.5)
p = bn.inference.probability(model_c, event={'Y': ('>', 1)}, evidence={'X': 0.5})
print('\nP(Y > 1 | X=0.5): %.3f' % p)


# %% Predict a continuous variable for every row: columns Y (mean) and Y_std
print('\nPredictions of Y:')
print(bn.predict(model_c, df_c, variables=['Y']).head())


# %% Counterfactual on the sprinkler network
# The sprinkler was on without rain and the grass was dry. Would rain have made it wet?
sprinkler = bn.fetch('sprinkler')
q_cf = bn.inference.counterfactual(
    sprinkler,
    variables=['Wet_Grass'],
    evidence={'Rain': 0, 'Sprinkler': 1, 'Wet_Grass': 0},
    do={'Rain': 1},
    seed=0)
print('\nCounterfactual Wet_Grass:')
print(q_cf.df)


# %% d-separation: independence according to the graph
print('\nSprinkler independent of Rain:', bn.inference.dsep(sprinkler, 'Sprinkler', 'Rain'))
print('Sprinkler independent of Rain given Cloudy:', bn.inference.dsep(sprinkler, 'Sprinkler', 'Rain', evidence='Cloudy'))


print('\n' + '=' * 70)
print('Inference example completed successfully.')
print('=' * 70)
