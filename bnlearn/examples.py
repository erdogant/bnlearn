import bnlearn as bn
bn.set_logger('info')

# %%
import numpy as np
import bnlearn as bn

# 1. The true network
truth = bn.fetch('sprinkler')

# 2. Learn the structure several times from different samples
models = {}
for n in [10, 100, 1000, 10000]:
    runs1 = []
    runs2 = []
    for seed in range(8):
        df = bn.sampling(truth, n=n, seed=seed)
        runs1.append(bn.structure_learning.fit(df, methodtype='hc', scoretype='bic'))
        runs2.append(bn.structure_learning.fit(df, methodtype='ex', scoretype='bic'))
    models[f'Hill climbing, n={n}'] = runs1
    models[f'Exhaustive, n={n}'] = runs2

# 3. One dot per run: how many true edges were found with the right direction?
out = bn.plot_stability(models, truth)

# The counts per run are returned as a DataFrame
print(out['counts'].groupby('label')[['correct', 'extra', 'missing', 'reversed']].mean())


# A plain list of models gives a single row
bn.plot_stability(models['Hill climbing, n=1000'], truth)

# Count another kind of error: 'extra', 'missing', 'reversed' or 'edges'
bn.plot_stability(models, truth, metric='extra')

# Draw into your own axis
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 2.5))
bn.plot_stability(models, truth, ax=ax, title='Stability', showfig=False)

# %%
import numpy as np
import pandas as pd
import bnlearn as bn

np.random.seed(42)
n = 1000

# Root node: land area (m²)
land_area = np.random.uniform(150, 1000, n)

house_size = 70 + 0.25 * land_area + np.random.uniform(-15, 15, n)
garden_size = -20 + 0.50 * land_area + np.random.uniform(-30, 30, n)
energy_cost = 450 + 18 * house_size + np.random.uniform(-300, 300, n)
house_value = (100000 + 3200 * house_size + 250 * garden_size + np.random.uniform(-50000, 50000, n))
maintenance_cost = (500 + 12 * house_size + 4 * garden_size + np.random.uniform(-400, 400, n))

df = pd.DataFrame({
    'land_area': land_area,
    'house_size': house_size,
    'garden_size': garden_size,
    'energy_cost': energy_cost,
    'house_value': house_value,
    'maintenance_cost': maintenance_cost
})


# %% True DAG
DAG = bn.make_DAG([
    ('land_area', 'house_size'),
    ('land_area', 'garden_size'),
    ('house_size', 'energy_cost'),
    ('house_size', 'house_value'),
    ('garden_size', 'house_value'),
    ('house_size', 'maintenance_cost'),
    ('garden_size', 'maintenance_cost')
])
# True weighted adjacency matrix
adjmat_true = pd.DataFrame(
    0.0,
    index=df.columns,
    columns=df.columns
)

adjmat_true.loc['land_area', 'house_size'] = 0.25
adjmat_true.loc['land_area', 'garden_size'] = 0.50
adjmat_true.loc['house_size', 'energy_cost'] = 18
adjmat_true.loc['house_size', 'house_value'] = 3200
adjmat_true.loc['garden_size', 'house_value'] = 250
adjmat_true.loc['house_size', 'maintenance_cost'] = 12
adjmat_true.loc['garden_size', 'maintenance_cost'] = 4

# Store in model dictionary
DAG['adjmat'] = adjmat_true

# Plot the true DAG
# bn.plot(DAG)
dotgraph = bn.plot_graphviz(DAG)
dotgraph



# %%
import bnlearn as bn
DAG = bn.fetch(name='house_property')
bn.plot(DAG, output='graphviz')
# Use the built-in generator with the same style as the manual example above:
# reproducible + uniform noise around the linear relations.
df = bn.fetch(name='house_property', as_dataframe=True, n=1000, seed=42, noise='uniform')

model_gbn = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
model_gbn = bn.parameter_learning.fit(model_gbn, df, cg_weight_agg='mean')
print(model_gbn['adjmat'])

# Compute edge strength
model_gbn = bn.independence_test(model_gbn, df)

# Visualize the learned DAG
title = 'BIC-G recovered DAG'
G = bn.plot(model_gbn, output='static', title=title)
D = bn.plot(model_gbn, output='graphviz', title=title)
D

bn.compare(DAG, model_gbn)

# %%
import bnlearn as bn
DAG = bn.fetch(name='house_property')
bn.plot(DAG, output='graphviz')
df = bn.fetch(name='house_property', as_dataframe=True, n=1000, seed=42, noise='uniform')

Gtrue = bn.plot(DAG, output='static')
Dtrue = bn.plot(DAG, output='graphviz')
Dtrue

# LiNGAM-based causal discovery
model_lingam = bn.structure_learning.fit(df, methodtype='direct-lingam')
print(model_lingam['adjmat'])

# Visualize the learned DAG
title = 'Direct-LiNGAM recovered DAG'
G = bn.plot(model_lingam, output='static', title=title)
D = bn.plot(model_lingam, output='graphviz', title=title)
D


# %%
import bnlearn as bn
model = bn.fetch(name='garden')
df = bn.sampling(model, n=1000)

G = bn.plot(model, output='static')
bn.plot(model, output='graphviz')
print(df.corr())

df1 = bn.fetch('garden', as_dataframe=True, n=1000, seed=0, noise='uniform')
print(df1.corr())

# model = bn.parameter_learning.fit(model, df)
# out = bn.print_CPD(model)

# %%
import bnlearn as bn
df = bn.fetch(name='garden', as_dataframe=True, n=100)

ex = bn.structure_learning.fit(df, methodtype='ex', scoretype='bic-g')
hc = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
# ex = bn.independence_test(ex, df)
# def edges_of(model):
#     A = model['adjmat']
#     return sorted((s, t) for s in A.index for t in A.columns if A.loc[s, t])

# print(edges_of(ex))
# print(edges_of(hc))

bn.plot(ex, title='Ex', output='graphviz')
bn.compare(model, ex, pos=G['pos'], title1='ground truth', title2='Exhaustive')
bn.compare(model, hc, pos=G['pos'], title1='ground truth', title2='HC')

bn.compare(model, ex, pos=G['pos'], title1='ground truth', title2='Exhaustive', side_by_side=True, figsize=(15, 8))
bn.compare(model, hc, pos=G['pos'], title1='ground truth', title2='HC', side_by_side=True, figsize=(15, 8), confusion_matrix=False)

# %% hnet + bnlearn
import bnlearn as bn
from hnet import hnet

truth = bn.fetch(name='sprinkler', as_dataframe=False)
true_DAG = bn.make_DAG(truth)


df = bn.fetch(name='sprinkler', as_dataframe=True)
# df = bn.impute.mice(df)
# model = bn.structure_learning.fit(df, methodtype='hc', skeleton='hnet', params_hnet={'alpha': 0.05, 'y_min': 10, 'multtest': 'holm'})
model = bn.structure_learning.fit(df)

G = bn.plot(model, params_static={'layout': 'graphviz_layout_custom'})
D = bn.plot(model, output='graphviz')
# M = bn.plot(model, output='mermaid')
# H = bn.plot(model, output='interactive', params_interactive={'showfig': False})

# bn.plot_stability(model, true_DAG)

 # 'adjmat': target     Cloudy  Sprinkler   Rain  Wet_Grass
 # source
 # Cloudy      False      False   True      False
 # Sprinkler    True      False  False       True
 # Rain        False      False  False       True
 # Wet_Grass   False      False  False      False,

# %%
import bnlearn as bn
df = bn.fetch(name='titanic', as_dataframe=True)
df.to_csv(r'd:\temp\titanic.csv', index=False)
df = bn.fetch(name='asia', as_dataframe=True)
df.to_csv(r'd:\temp\asia.csv', index=False)
df = bn.fetch(name='alarm', as_dataframe=True)
df.to_csv(r'd:\temp\alarm.csv', index=False)

# %%
import bnlearn as bn

# 'info', 'warning', 'error', 'trace', None
bn.set_logger('info')

# Load dataset
df = bn.fetch(name='auto_mpg', as_dataframe=True)
del df['origin']

# Perform structure learning
model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg')
model = bn.independence_test(model, df, prune=False)
G = bn.plot(model, edge_label='logp', output='static', title='HC')
# Constrained structure learning
model_cs = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg', skeleton='hnet')
model_cs = bn.independence_test(model_cs, df, prune=False)
Gcs = bn.plot(model_cs, edge_label='logp', output='static', pos=G['pos'], title='HC+HNET')

# dotgraph
bn.plot(model, edge_label='logp', output='graphviz')
# Interactive graph
G = bn.plot(model, edge_label='logp', output='interactive', params_interactive={'type':'flowgraph', 'layout':'dagre', 'filepath':r'd:\temp\out1.html', 'showfig': False})

# Comparison
bn.compare(model, model_cs, side_by_side=False, title1='HC+HNET', title2='HC', params_static={'layout': 'graphviz_layout_custom'}, confusion_matrix=False)
bn.compare(model, model_cs, side_by_side=True, figsize=(14, 8), title1='HC+HNET', title2='HC', params_static={'layout': 'graphviz_layout_custom'}, confusion_matrix=True)

# %%

from distfit import distfit
import pandas as pd
import bnlearn as bn

# Load the predictive maintenance dataset
df = bn.fetch('predictive_maintenance', as_dataframe=True)
print(df.head())

del df['UDI']
del df['Product ID']
del df['Type']

# bnlearn's infer_data_type automatically classifies each column:
# continuous: Air temperature, Process temperature, Rotational speed, Torque, Tool wear
# discrete:   Machine failure, TWF, HDF, PWF, OSF, RNF

# Learn causal structure on mixed dataset
model_cg = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg')
model_cg = bn.parameter_learning.fit(model_cg, df, methodtype='cg')

# Remove edges that are not significant (optional)
model_cg= bn.independence_test(model_cg, df, prune=True)

# Visualize
_ = bn.plot(model_cg, title='Predictive Maintenance: Mixed Dataset DAG', edge_label='logp')
G = bn.plot(model_cg, title='Predictive Maintenance: Mixed Dataset DAG', output='interactive', edge_label='logp')
dotgraph = bn.plot(model_cg, output='graphviz')
dotgraph

# Inspect discrete CPTs
cpd_dict = bn.print_CPD(model_cg)

# Inspect continuous regression parameters
for cpd in model_cg['continuous_cpds']:
    print(f"\nNode: {cpd['variable']}")
    print(f"  Parents: {cpd['disc_parents']} (discrete), {cpd['cont_parents']} (continuous)")


# %%
# =============================================================================
# DO CALCULUS
# =============================================================================
import bnlearn as bn

# Load the classic sprinkler DAG + CPDs
model = bn.fetch('sprinkler')
bn.plot(model)   # optional visualization

# -------------------------------------------------
# 1. Observational query  (conditioning)
#    P(Wet_Grass | Sprinkler=1)
# -------------------------------------------------
query_obs = bn.inference.fit(
    model,
    variables=['Wet_Grass'],
    evidence={'Sprinkler': 1}
)
print(query_obs)
# → P(Wet_Grass=1 | Sprinkler=1) ≈ 0.927

# -------------------------------------------------
# 2. Interventional query  (do-operator)
#    P(Wet_Grass | do(Sprinkler=1))
# -------------------------------------------------
query_do = bn.inference.fit(
    model,
    variables=['Wet_Grass'],
    do={'Sprinkler': 1}
)
print(query_do)
# → P(Wet_Grass=1 | do(Sprinkler=1)) ≈ 0.945



# =============================================================================
# # P(Wet_Grass | do(Sprinkler=1), Rain=1)
# =============================================================================
query_mix = bn.inference.fit(
    model,
    variables=['Wet_Grass'],
    do={'Sprinkler': 1},
    evidence={'Rain': 1}
)
print(query_mix)
# → ≈ 0.99


# =============================================================================
# # Any nodes can be intervened on (they must not also appear in evidence)
# =============================================================================
query_multi = bn.inference.fit(
    model,
    variables=['Wet_Grass'],
    do={'Sprinkler': 1, 'Rain': 0}
)

print(query_do.text)

# %%

import numpy as np
import pandas as pd
from lingam.utils import make_dot
import bnlearn as bn

# Number of samples
n = 1000

# Step 1: Initialize root node
x3 = np.random.uniform(size=n)

# Step 2: Create dependent variables
x0 = 3.0 * x3 + np.random.uniform(size=n)
x2 = 6.0 * x3 + np.random.uniform(size=n)

# Step 3: Create further dependencies
x5 = 4.0 * x0 + np.random.uniform(size=n)

# Step 4: Create final dependencies
x1 = 3.0 * x0 + 2.0 * x2 + np.random.uniform(size=n)
x4 = 8.0 * x0 - 1.0 * x2 + np.random.uniform(size=n)
x6 = x1 + x2 + x3 + np.random.uniform(size=n)

# Create DataFrame
df = pd.DataFrame(np.array([x0, x1, x2, x3, x4, x5, x6]).T, columns=['x0', 'x1', 'x2', 'x3', 'x4', 'x5', 'x6'])
df.head()

# Define adjacency matrix
m = np.array([[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
             [3.0, 0.0, 2.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 6.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
             [8.0, 0.0,-1.0, 0.0, 0.0, 0.0],
             [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
# dot = make_dot(m)
# dot

import bnlearn as bn

model = bn.structure_learning.fit(df, methodtype='direct-lingam')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='aic-g')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='loglik-g')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='auto')

print(model['adjmat'])
_ = bn.plot(model)
_ = bn.plot(model, output='interactive')

# model = bn.independence_test(model, df, prune=True)
# fig = bn.plot(model, edge_label='weight')

# dotgraph = bn.plot(model, edge_label='weight', output='graphviz')
# dotgraph


# %%
# Add nodes that are not connected to anything (e.g. a ground-truth
# graph for scoring a causal discovery method)
import bnlearn as bn
edges = [('A', 'B'), ('A', 'C')]
DAG = bn.make_DAG(edges, isolated_nodes=['D', 'E'])
DAG['adjmat'].columns.tolist()
# ['A', 'B', 'C', 'D', 'E']
bn.plot(DAG)

dotgraph = bn.plot(DAG, output='graphviz')
dotgraph



# %%
# Import libraries
import bnlearn as bn

# Load dataset
df = bn.fetch(name='auto_mpg', as_dataframe=True)
del df['origin']

# Perform structure learning
# model = bn.structure_learning.fit(df, methodtype='direct-lingam', params_lingam={'random_state': 2})
model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='aic-g')
# model = bn.structure_learning.fit(df, methodtype='hc', scoretype='loglik-g')

# Compute edge strength
model = bn.independence_test(model, df, prune=True)

# Create visualizations
G = bn.plot(model)
# dotgraph = bn.plot(model, output='graphviz')
# dotgraph
# dotgraph.view(filename=r'dotgraph_auto_mpg_lingam_direct')


# %%
import numpy as np
import pandas as pd
import bnlearn as bn

rng = np.random.default_rng(42)
n = 1000

A = rng.normal(size=n)
B = 1.8 * A + rng.normal(scale=0.5, size=n)
C = -0.9 * B + rng.normal(scale=0.5, size=n)

df = pd.DataFrame({
    'A': A,
    'B': B,
    'C': C,
})

model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-g')
print(model['model_edges'])
print(model['structure_scores'])
bn.plot(model)

model = bn.structure_learning.fit(df, methodtype='hc', scoretype='aic-g')
print(model['model_edges'])
print(model['structure_scores'])
bn.plot(model)


model = bn.structure_learning.fit(df, methodtype='hc', scoretype='loglik-g')
print(model['model_edges'])
print(model['structure_scores'])
bn.plot(model)



# %% Continous and mixed
import bnlearn as bn

# Load example mixed dataset
df = bn.fetch(name='auto_mpg', as_dataframe=True)
del df['origin']

scoretype = 'bic-g'
# scoretype = 'aic-g'
# scoretype = 'loglik-g'

# Structure learning
model = bn.structure_learning.fit(df, methodtype='hc', scoretype=scoretype)

# Compute edge strength
model = bn.independence_test(model, df)

bn.plot(model, edge_label='logp')

dotgraph = bn.plot(model, edge_label='logp', output='graphviz')
dotgraph

# Parameter learning
model = bn.parameter_learning.fit(model, df)

# Print the CPDs
# bn.print_CPD(model)

# Make inference
q1 = bn.inference.fit(model, variables=['acceleration'], evidence={'model_year': 70})


# %%
# import bnlearn as bn
# bn.system_info()

import bnlearn as bn
model = bn.fetch('sprinkler')

# every returned row has Rain=1 and Cloudy=0
df = bn.sampling(model, n=100, evidence={'Rain': 1, 'Cloudy': 0})
df = bn.sampling(model, n=100, evidence={'Rain': 1})
df = bn.sampling(model, n=100,  methodtype='bayes', evidence={'Rain': 1})

# %%
import bnlearn as bn
import numpy as np

n = np.random.randint(10, 1000)
DAG = bn.fetch('sprinkler')
df = bn.sampling(DAG, n=n, methodtype='gibbs')
model = bn.structure_learning.fit(df, start_dag=DAG)
model = bn.structure_learning.fit(df, start_dag='test')

bn.plot(model)

# %%
import bnlearn as bn

# Define the causal dependencies based on your expert/domain knowledge.
# Left is the source, and right is the target node.
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Create the DAG
# DAG = bn.make_DAG(edges)
DAG = bn.make_DAG(edges, methodtype='bayes')
# bn.plot(DAG)

# Generate data
df = bn.sampling(DAG, n=10)
model = bn.structure_learning.fit(df, start_dag=DAG)
bn.plot(model)

# Nothing is changed for the DAG. Only the CPDs are estimated now.
bn.compare(DAG, model)


# %%
import bnlearn as bn
import numpy as np

DAG = bn.fetch('sprinkler')
n = np.random.randint(10, 1000)
df = bn.sampling(DAG, n=n, methodtype='gibbs')
assert df.shape == (n, 4)

n = np.random.randint(10, 1000)
DAG = bn.fetch('sprinkler')
df = bn.sampling(DAG, n=n, methodtype='bayes')
assert df.shape == (n, 4)

# %%

# Saving and loading
import bnlearn as bn

# Load example mixed dataset
df = bn.fetch(name='sprinkler', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)
model = bn.independence_test(model, df, test='chi_square', prune=True)
model = bn.parameter_learning.fit(model, df)

G = bn.plot(model, output='static', edge_label='logp')
bn.plot(model, output='graphviz')

#%%
import bnlearn as bn
edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
CPD = bn.build_cpts_from_structure(edges, variable_card=3)
DAG = bn.make_DAG(edges, CPD=CPD, methodtype='naivebayes')
fig = bn.plot(DAG)

#%%

import bnlearn as bn


# Define the causal dependencies based on your expert/domain knowledge.
# Left is the source, and right is the target node.
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]


# Create the DAG
model = bn.make_DAG(edges)

DAG = model['model']
CPDs = {}
for cpd in DAG.get_cpds():
    CPDs[cpd.variable] = bn.query2df(cpd)['p']

# Plot the DAG
bn.plot(model)
G = bn.plot(model, output='interactive')
#
# q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Sprinkler':0})
# print(q1.df)

#%%

# Import the library
from pgmpy.factors.discrete import TabularCPD

# Cloudy
cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.3], [0.7]])
print(cpt_cloudy)

cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                      values=[[0.8, 0.2],
                              [0.2, 0.8]],
                      evidence=['Cloudy'], evidence_card=[2])
print(cpt_rain)

cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                           values=[[0.5, 0.9],
                                   [0.5, 0.1]],
                           evidence=['Cloudy'], evidence_card=[2])
print(cpt_sprinkler)


cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                           values=[[1, 0.1, 0.1, 0.01],
                                   [0, 0.9, 0.9, 0.99]],
                           evidence=['Sprinkler', 'Rain'],
                           evidence_card=[2, 2])
print(cpt_wet_grass)

# Update DAG with the CPTs
model = bn.make_DAG(edges)
model = bn.make_DAG(model)
model = bn.make_DAG(edges, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass])
model = bn.make_DAG(model, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass])

# Print the CPTs
bn.print_CPD(model)

q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Sprinkler':0})
print(q1.df)

# %%
# Saving and loading
import bnlearn as bn

# Load example mixed dataset
df = bn.fetch(name='sprinkler', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)
model = bn.independence_test(model, df, test='chi_square', prune=True)
model = bn.parameter_learning.fit(model, df)

filepath = 'model_bnlearn.pkl'
bn.save(model, filepath)
bn.load(filepath)

#%%
import bnlearn as bn

# Load dataset
df = bn.fetch('predictive_maintenance', as_dataframe=True)

# Get discrete columns
cols = ['Type', 'Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
df = df[cols]

# Structure learning
model = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
# [bnlearn] >Computing best DAG using [hc]
# [bnlearn] >Set scoring type at [bds]
# [bnlearn] >Compute structure scores for model comparison (higher is better).

# Compute edge weights using ChiSquare independence test.
model = bn.independence_test(model, df, test='chi_square', prune=True)

# Plot the best DAG
# bn.plot(model, edge_label='logp', params_static={'maxscale': 4, 'figsize': (15, 15), 'font_size': 14, 'arrowsize': 10})

# dotgraph = bn.plot(model, edge_label='logp', output='graphviz')
# dotgraph

# Store to pdf
model = bn.parameter_learning.fit(model, df, methodtype='bayes')


#%%
import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD

# Define the structure
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Define CPTs manually with consistent evidence_card

# Cloudy has no parents
cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=3,
                        values=[[0.2], [0.3], [0.5]])

# Sprinkler | Cloudy (Cloudy has 3 values)
cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                           values=[[0.9, 0.6, 0.1],  # Sprinkler=0
                                   [0.1, 0.4, 0.9]], # Sprinkler=1
                           evidence=['Cloudy'], evidence_card=[3])

# Rain | Cloudy (Cloudy has 3 values)
cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                      values=[[0.8, 0.5, 0.2],  # Rain=0
                              [0.2, 0.5, 0.8]], # Rain=1
                      evidence=['Cloudy'], evidence_card=[3])

# Wet_Grass | Sprinkler, Rain (both binary)
cpt_wetgrass = TabularCPD(variable='Wet_Grass', variable_card=2,
                          values=[[1.0, 0.1, 0.1, 0.01],  # Wet_Grass=0
                                  [0.0, 0.9, 0.9, 0.99]], # Wet_Grass=1
                          evidence=['Sprinkler', 'Rain'], evidence_card=[2, 2])


# Add CPTs to model
model = bn.make_DAG(edges, CPD=[cpt_sprinkler, cpt_rain, cpt_wetgrass, cpt_cloudy])

# Make inferences
q = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})


#%%
# Import the library
import bnlearn as bn

# Define the network structure
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Get parent nodes from the edges
parents = bn.get_parents(edges)
print(parents)

# For each parent node we need to define the CPT
cpt_cloudy = bn.generate_cpt('Cloudy', parents.get('Cloudy'), variable_card=2)
cpt_sprinkler = bn.generate_cpt('Sprinkler', parents.get('Sprinkler'), variable_card=2)
cpt_rain = bn.generate_cpt('Rain', parents.get('Rain'), variable_card=2)
cpt_wetgrass = bn.generate_cpt('Wet_Grass', parents.get('Wet_Grass'), variable_card=2)

# Create the DAG with custom CPTs. The order of the CPTs does not matter.
model = bn.make_DAG(edges, CPD=[cpt_sprinkler, cpt_rain, cpt_wetgrass, cpt_cloudy])
# model = bn.make_DAG(edges, CPD=None)

G = bn.plot(model)

# Print the CPD
d = bn.print_CPD(model)

# Make inferences
q = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})

#%%
import bnlearn as bn

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# edges = [('Cloudy', 'Sprinkler'),
#          ('Cloudy', 'Rain'),
#          ('Cloudy', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges, methodtype='naivebayes')

# Describe the error:
# [bnlearn] >naivebayes DAG created.
# [bnlearn] >Error: Model can only have edges outgoing from: Cloudy
# [bnlearn] >Error: Invalid structure for NaiveBayes model.
# [bnlearn] >All nodes must have the same parent (the class variable).
# [bnlearn] >Use methodtype='bayes' instead if you have a more complex dependency structure.


#%%
import bnlearn as bn

edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
model = bn.make_DAG(edges, CPD=None, methodtype='naivebayes')
d = bn.print_CPD(model)

model = bn.make_DAG(edges, CPD=None, methodtype=None)
model = bn.make_DAG(edges, CPD=None, methodtype='markov')
bn.plot(model)
bn.print_CPD(model)

edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
model = bn.make_DAG(edges, CPD=None)
model = bn.make_DAG(edges, CPD=None, methodtype='naivebayes')
model = bn.make_DAG(edges, CPD=None, methodtype='bayes')
model = bn.make_DAG(edges, CPD=None, methodtype='DBN')

#%%
edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
parents = bn.get_parents(edges)
# {'B': ['A'], 'C': ['A'], 'D': ['A'], 'A': []}

cpt_A = bn.generate_cpt('A', parents.get('A'), variable_card=2)
cpt_B = bn.generate_cpt('B', parents.get('B'), variable_card=3)
cpt_C = bn.generate_cpt('C', parents.get('C'), variable_card=4)
cpt_D = bn.generate_cpt('D', parents.get('D'), variable_card=2)

# Create DAG with default CPD values
DAG = bn.make_DAG(edges, CPD=[cpt_A, cpt_B, cpt_C, cpt_D])

#  Print cpds
bn.print_CPD(DAG)
bn.plot(DAG)




# %% Example from sphinx
# Import the library
import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD


edges = [
    ('Cloudy', 'Sprinkler'),
    ('Cloudy', 'Rain'),
    ('Sprinkler', 'Wet_Grass'),
    ('Rain', 'Wet_Grass'),
]

# Genrate Placeholder CPDs
CPD = bn.build_cpts_from_structure(edges, variable_card=2)
# Create DAG with default CPD values
DAG = bn.make_DAG(edges, CPD=CPD)
bn.plot(DAG)

q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})


# Import the library
# Cloudy
cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.5], [0.5]])
print(cpt_cloudy)

# Sprinkler
cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                           values=[[0.5, 0.9],
                                   [0.5, 0.1]],
                           evidence=['Cloudy'], evidence_card=[2])
print(cpt_sprinkler)

# Rain
cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                      values=[[0.8, 0.2],
                              [0.2, 0.8]],
                      evidence=['Cloudy'], evidence_card=[2])
print(cpt_rain)

# Wet Grass
cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                           values=[[1, 0.1, 0.1, 0.01],
                                   [0, 0.9, 0.9, 0.99]],
                           evidence=['Sprinkler', 'Rain'],
                           evidence_card=[2, 2])
print(cpt_wet_grass)

DAG = bn.make_DAG(DAG, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass])


d_cpts = bn.print_CPD(DAG)

q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})


#%%
import bnlearn as bn

# Load asia DAG
model = bn.fetch('asia')
# plot ground truth
G = bn.plot(model)

Gi = bn.plot(model, output='interactive')

bn.print_CPD(model)

# Lets create an example dataset with 100 samples and make inferences on the entire dataset.
df = bn.sampling(model, n=1000)

model_learned = bn.structure_learning.fit(df)


# %%
import bnlearn as bn
# Load example DataFrame
df_as = bn.fetch('titanic', as_dataframe=True)
del df_as['PassengerId']

# dfhot, dfnum = bn.df2onehot(df_as)
df_as = bn.impute.knn(df_as)

# Train model
# model_as = bn.structure_learning.fit(df_as, methodtype='hc', scoretype='bic')
# model_as_p = bn.parameter_learning.fit(model_as, df_as, methodtype='bayes')

model = bn.structure_learning.fit(df_as, methodtype='hc')
model = bn.parameter_learning.fit(model, df_as)

# Do the inference
variables=['Sex', 'Parch', 'Embarked']
evidence={'Survived':0, 'Pclass':1}
query = bn.inference.fit(model, variables=variables, evidence=evidence, to_df=True, plot=True)
# print(query.text)

# print(query)
# print(query.df)
# bn.query2df(query)
# bn.query2df(query, variables=['Sex'])


query = bn.inference.fit(model, variables=['Sex'], evidence={'Survived':1}, plot=True)
query = bn.inference.fit(model, variables=['Sex'], evidence={'Survived':0, 'Pclass':1}, plot=True)
query = bn.inference.fit(model, variables=['Parch'], evidence={'Survived':0, 'Pclass':1}, plot=True)
query = bn.inference.fit(model, variables=['Parch', 'Sex', 'Survived'], evidence={'Embarked': 'S', 'Pclass': 1}, plot=True)
query = bn.inference.fit(model, variables=['Parch', 'Sex', 'Survived'], do={'Embarked': 'S', 'Pclass': 1}, plot=True)


#%%
import bnlearn as bn
model = bn.fetch('asia')
G = bn.plot(model)
bn.plot(model, output='graphviz')

# %% Impute categorical values
import bnlearn as bn
import pandas as pd
import numpy as np
# bn.impute.knn
# bn.impute.mice


# Load the dataset
df = pd.read_fwf('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original', header=None)
df.columns = ["mpg","cylinders","displacement","horsepower", "weight","acceleration","model_year","origin_car"]
df[["origin","car_name"]] = df["origin_car"].str.split("\t", expand=True)
df["origin"] = df["origin"].str.replace(".", "", regex=False).astype(int)
df["car_name"] = df["car_name"].str.strip('"')
df = df.drop(columns="origin_car")

df.loc[1]=df.loc[0]
df.loc[11]=df.loc[10]
df.loc[50]=df.loc[20]

index_nan = [0, 10, 20]
carnames = df['car_name'].loc[index_nan]

df['car_name'].loc[index_nan]=None
df.isna().sum()

# KNN imputer
dfnew = bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns=['car_name'])
# Results
np.all(dfnew['car_name'].loc[index_nan].values==carnames.values)

# MICE imputer
dfnew = bn.impute.mice(df, max_iter=5, string_columns='car_name')
# Results
np.all(dfnew['car_name'].loc[index_nan].values==carnames.values)



df = pd.DataFrame({'age': [25, np.nan, 27], 'income': [50000, 60000, np.nan], 'city': ['New York', np.nan, 'Los Angeles']})
# bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns='city')
# bn.impute.mice(df, max_iter=5, string_columns='city')
bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns='city')
bn.impute.mice(df, max_iter=5, string_columns='city')


# %% Issue 81
# It implements MICE using the function bn.impute.mice function that performs Multiple Imputation by Chained Equations (MICE) on numeric columns while handling string/categorical columns.
# The code is based on the already implemented code by Erdogan on imputation using knn.

# Key features include:

# Supports MICE imputation for numeric columns.
# String/categorical columns are encoded before imputation and restored post-imputation.
# Includes options to specify the imputation estimator, number of iterations (max_iter), and verbosity level for logging.
# Numeric columns are auto-identified and converted for imputation where necessary.
# This enhancement improves missing data handling and supports mixed-type datasets.

# Key changes include:

# Created a new file impute.py for imputation related functions
# Moved the existing code for imputation and renamed it to bn.impute.knn
# Implemented the MICE function
# Updated the impute.rst file to include examples of both types of imputation

import bnlearn as bn
import pandas as pd
import numpy as np

df = pd.DataFrame({'age': [25, np.nan, 27], 'income': [50000, 60000, np.nan], 'city': ['New York', np.nan, 'Los Angeles']})
bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns='city')
bn.impute.mice(df, max_iter=5, string_columns='city')


# %%
import bnlearn as bn
# Load example mixed dataset
df = bn.fetch(name='sprinkler', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)

model = bn.independence_test(model, df, test='chi_square', prune=True)
model = bn.parameter_learning.fit(model, df)


#%% Issue 100
import bnlearn as bn
import pandas as pd

# Example DataFrame
df = pd.DataFrame({
    'A': [0, 1, 0, 1, 0, 1],
    'B': [1, 1, 0, 0, 1, 1],
    'C': [0, 1, 0, 1, 0, 1],
    'D': [1, 0, 1, 0, 1, 0],
})

model = bn.structure_learning.fit(df)
edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]


# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
model = bn.parameter_learning.fit(DAG, df)

# A DBN requires columns with (variable, time slice): combine each row with the next row
df_dbn = pd.concat([df.iloc[:-1].reset_index(drop=True), df.iloc[1:].reset_index(drop=True)], axis=1)
df_dbn.columns = [(col, t) for t in (0, 1) for col in df.columns]
DAG = bn.make_DAG(edges, methodtype='DBN')
model = bn.parameter_learning.fit(DAG, df_dbn)

# Print CPDs
CPD = bn.print_CPD(model)

bn.check_model(CPD)
bn.check_model(model)

bn.plot(model, output='interactive', params_interactive={'filepath': r'c:/temp/bnlearn.html'})
bn.plot(model, output='static')

dot = bn.plot(model, output='graphviz')


# %% Issue #103

import bnlearn as bn
import matplotlib.pyplot as plt

df = bn.fetch('sprinkler', as_dataframe=True)
model = bn.structure_learning.fit(df)

# Figure is visible and created
fig = bn.plot(model, params_static={'visible': True, 'showplot': True})

# Figure is visible but not created
fig = bn.plot(model, params_static={'visible': True, 'showplot': False})
plt.show()

# Figure is not visible but but created
fig = bn.plot(model, params_static={'visible': False, 'showplot': True})

# Figure is not visible but but created
fig = bn.plot(model, params_static={'visible': False, 'showplot': False})
plt.show()

# %%
import matplotlib.pyplot as plt
import bnlearn as bn

# Load sprinkler dataset
df = bn.fetch('asia', as_dataframe=True)


cii_tests = ['chi_square', 'pearsonr', 'g_sq', 'log_likelihood', 'freeman_tuckey', 'modified_log_likelihood', 'neyman', 'cressie_read', 'power_divergence']

for cii_test in cii_tests:
    # Learn the DAG in data using hillclimbsearch and BIC
    model = bn.structure_learning.fit(df, methodtype='pc', scoretype='bic', params_pc={'ci_test': cii_test,'alpha': 0.05})
    # model = bn.structure_learning.fit(df, methodtype='pc', params_pc={'ci_test':'freeman_tuckey','alpha': 0.05})

    # Compute edge weights using ChiSquare independence test.
    model = bn.independence_test(model, df, test='chi_square', prune=False)

    # Plot the best DAG
    bn.plot(model, edge_label='logp', params_static={'maxscale': 4, 'figsize': (15, 15), 'font_size': 14, 'arrowsize': 10})
    bn.plot(model)


# Plot using graphiviz
dot = bn.plot(model, edge_label='logp', output='graphviz')
dot

# %%
import matplotlib.pyplot as plt
import bnlearn as bn

# Load sprinkler dataset
df = bn.fetch('asia', as_dataframe=True)
df.columns

# Learn the DAG in data using hillclimbsearch and BIC
model = bn.structure_learning.fit(df, methodtype='hillclimbsearch', scoretype='bic')
# model = bn.structure_learning.fit(df, methodtype='tan', class_node='smoke')
# model = bn.structure_learning.fit(df, methodtype='tan', class_node='smoke')
# model = bn.structure_learning.fit(df, methodtype='cl', root_node='smoke')
# model = bn.structure_learning.fit(df, methodtype='cl')
# model = bn.structure_learning.fit(df, methodtype='nb', root_node='smoke')


# Compute edge weights using ChiSquare independence test.
model = bn.independence_test(model, df, test='chi_square', prune=False)

# Plot the best DAG
bn.plot(model, edge_label='logp', params_static={'maxscale': 4, 'figsize': (15, 15), 'font_size': 14, 'arrowsize': 10})

# Plot using graphiviz
dot = bn.plot(model, edge_label='logp', output='graphviz')
dot

# %%
import bnlearn as bn
# Load example mixed dataset
df = bn.fetch(name='sprinkler', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)

# Plot
# bn.plot(model, params_static={'figsize': (5, 5), 'font_size': 8, 'arrowsize': 15, 'layout': 'spring_layout'}, node_size=1000)
bn.plot(model);
bn.plot(model, edge_label='logp');
# bn.plot(model, output='interactive')

# Dot graph
dotgraph = bn.plot(model, output='graphviz')
dotgraph
# Create pdf
# dotgraph.view(filename=r'c:/temp/dotgraph')

# Compute edge strength with the chi_square test statistic
model2 = bn.independence_test(model, df, test='chi_square', prune=False)
bn.plot(model2)
bn.plot(model2, edge_label='logp');

# Dot graph
dotgraph2 = bn.plot(model2, output='graphviz')
dotgraph2
dotgraph2 = bn.plot(model2, edge_label='logp', output='graphviz')
dotgraph2
# dotgraph.view(filename=r'c:/temp/dotgraph2')

# %%
import bnlearn as bn
import numpy as np
import pandas as pd
from lingam.utils import make_dot
# https://sites.google.com/view/sshimizu06/lingam
# https://github.com/cdt15/lingam/blob/master/examples/DirectLiNGAM.ipynb
# https://github.com/cdt15/lingam?tab=readme-ov-file
# https://github.com/cdt15/lingam/tree/master/examples
# https://sites.google.com/view/sshimizu06/lingam
# https://speakerdeck.com/sshimizu2006/lingam-python-package?slide=15

# https://causal-learn.readthedocs.io/en/latest/search_methods_index/index.html
# https://medium.com/@tanakaryo/overview-of-causal-discovery-and-lingam-as-representative-method-0f0e8c36c339
# https://www.pywhy.org/dowhy/v0.11.1/example_notebooks/dowhy_causal_discovery_example.html

# We create test data consisting of 6 variables.
# This data sets is a great example of the contribution of different variables.
# All viarables have the same size with n=1000 samples and have uniform distribution.
# We will create dependencies between variables and then let the model figure out what hte original values were.

# step 1: [x3] is initialized with uniform distribution.
# step 2: [x0] and [x2] is created by multiplication with values of [x3] and making them thus dependend of [x3].
# step 3: [x5] is created by multiplication with values of [x0]  and thus making it depended of [x0]
# step 4: [x1] and [x4] are created by multiplication with values of [x0] and thus making it depended of [x0]

#          x3
#         /  \
#       6      3
#       /       \
#     x2         x0
#     / \      /  |  \
#   -1   2    8   3    4
#   x4   etc           x5
#

n = 1000
# step 1
x3 = np.random.uniform(size=n)
# step 2
x0 = 3.0*x3 + np.random.uniform(size=n)
x2 = 6.0*x3 + np.random.uniform(size=n)
# step 3
x5 = 4.0*x0 + np.random.uniform(size=n)
# step 4
x1 = 3.0*x0 + 2.0*x2 + np.random.uniform(size=n)
x4 = 8.0*x0 - 1.0*x2 + np.random.uniform(size=n)
df = pd.DataFrame(np.array([x0, x1, x2, x3, x4, x5]).T ,columns=['x0', 'x1', 'x2', 'x3', 'x4', 'x5'])
df.head()

m = np.array([[0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
              [3.0, 0.0, 2.0, 0.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 6.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              [8.0, 0.0,-1.0, 0.0, 0.0, 0.0],
              [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
dot = make_dot(m)
dot

# To run Structure learning, we now can use the direct-lingam method for fitting.
model = bn.structure_learning.fit(df, methodtype='direct-lingam')

# When we no look at the output, we can see that the dependency values are very well recovered for the various variables.
print(model['adjmat'])
# target        x0        x1       x2   x3        x4       x5
# source
# x0      0.000000  2.987320  0.00000  0.0  8.057757  3.99624
# x1      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
# x2      0.000000  2.010043  0.00000  0.0 -0.915306  0.00000
# x3      2.971198  0.000000  5.98564  0.0 -0.704964  0.00000
# x4      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
# x5      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
G = bn.plot(model)
bn.plot(model, output='graphviz')

# Compute edge strength with the chi_square test statistic
model = bn.independence_test(model, df, prune=False)
print(model['adjmat'])
# target        x0        x1       x2   x3        x4       x5
# source
# x0      0.000000  2.987320  0.00000  0.0  8.057757  3.99624
# x1      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
# x2      0.000000  2.010043  0.00000  0.0 -0.915306  0.00000
# x3      2.971198  0.000000  5.98564  0.0 -0.704964  0.00000
# x4      0.000000  0.000000  0.00000  0.0  0.000000  0.00000
# x5      0.000000  0.000000  0.00000  0.0  0.000000  0.00000

# Using the causal_order_ properties, we can see the causal ordering as a result of the causal discovery.
print(model['causal_order'])
# ['x3', 'x0', 'x5', 'x2', 'x1', 'x4']

# We can draw a causal graph by utility funciton.
G = bn.plot(model, pos=G['pos'])
bn.plot(model, output='graphviz')
bn.plot(model, edge_label='logp', pos=G['pos'])
bn.plot(model, edge_label='logp', output='graphviz')

# %% Continous and mixed
import bnlearn as bn

# Load example mixed dataset
df = bn.fetch(name='auto_mpg', as_dataframe=True)
del df['origin']

# Structure learning
# model = bn.structure_learning.fit(df, methodtype='hc')
model = bn.structure_learning.fit(df, methodtype='pc', params_pc={'pearsonr': 'chi_square','alpha': 0.05})

# Compute edge strength
model = bn.independence_test(model, df)

bn.plot(model, edge_label='logp')

dotgraph = bn.plot(model, edge_label='logp', output='graphviz')
dotgraph

# Parameter learning
model = bn.parameter_learning.fit(model, df)

# Print the CPDs
bn.print_CPD(model)

# Make inference
q1 = bn.inference.fit(model, variables=['acceleration'], evidence={'model_year': 70})


# %% Get mpg dataset, and manually discritize dataset. Also use distfit for discritizing
import pandas as pd
import matplotlib.pyplot as plt
import bnlearn as bn

df = pd.read_fwf('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original', header=None)
df.columns = ["mpg","cylinders","displacement","horsepower", "weight","acceleration","model_year","origin_car"]
df[["origin","car_name"]] = df["origin_car"].str.split("\t", expand=True)
df["origin"] = df["origin"].str.replace(".", "", regex=False).astype(int)
df["car_name"] = df["car_name"].str.strip('"')

df = df.drop(columns="origin_car")
df.drop(['model_year', 'origin', 'car_name'], axis=1, inplace=True)

# df = bn.fetch(name='auto_mpg', as_dataframe=True)

df.dropna(inplace=True)
print(df.shape)
df.head()

#     mpg  cylinders  displacement  horsepower  weight  acceleration
# 0  18.0        8.0         307.0       130.0  3504.0          12.0
# 1  15.0        8.0         350.0       165.0  3693.0          11.5
# 2  18.0        8.0         318.0       150.0  3436.0          11.0
# 3  16.0        8.0         304.0       150.0  3433.0          12.0
# 4  17.0        8.0         302.0       140.0  3449.0          10.5


# Define horsepower bins based on domain knowledge
bins = [0, 100, 150, df['horsepower'].max()]

# Discretize horsepower using the defined bins
df['horsepower_category'] = pd.cut(df['horsepower'], bins=bins, labels=['low', 'medium', 'high'], include_lowest=True)

print(df[['horsepower', 'horsepower_category']].head())
#    horsepower horsepower_category
# 0       130.0              medium
# 1       165.0                high
# 2       150.0              medium
# 3       150.0              medium
# 4       140.0              medium

del df['horsepower']

# Set the cylinder to integers
df['cylinders'] = df['cylinders'].astype(int).astype(str)


# pip install distfit
# Import library
from distfit import distfit

cols = ['acceleration', 'mpg', 'displacement', 'weight']
for col in cols:
    # Initialize and set 95% CII
    dist = distfit(alpha=0.05)
    dist.fit_transform(df[col])

    # Make plot
    dist.plot()
    plt.show()

    bins = [df[col].min(), dist.model['CII_min_alpha'], dist.model['CII_max_alpha'], df[col].max()]
    # Discretize acceleration using the defined bins
    df[col + '_category'] = pd.cut(df[col], bins=bins, labels=['low', 'medium', 'high'], include_lowest=True)

    del df[col]


# Structure learning
model = bn.structure_learning.fit(df, methodtype='ex')
model = bn.structure_learning.fit(df, methodtype='hc')
model = bn.structure_learning.fit(df)

# Compute edge strength
model = bn.independence_test(model, df)

bn.plot(model, edge_label='logp')

dotgraph = bn.plot(model, edge_label='logp', output='graphviz')
dotgraph


# %% Continous and mixed
# https://www.pywhy.org/dowhy/v0.11.1/example_notebooks/dowhy_causal_discovery_example.html

import bnlearn as bn

# Download dataset
# df = pd.read_csv('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original',
#                  delim_whitespace=True, header=None,
#                  names = ['mpg', 'cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model year', 'origin', 'car name'])

# # Cleaning
# df.dropna(inplace=True)
# df.drop(['model year', 'origin', 'car name'], axis=1, inplace=True)


# Load example mixed dataset
# df = bn.fetch(name='auto_mpg', as_dataframe=True)
# del df['origin']
# df=df.iloc[:,0:5]

# Structure learning
model = bn.structure_learning.fit(df, methodtype='direct-lingam', params_lingam = {'random_state': 2})
# model = bn.structure_learning.fit(df, methodtype='ica-lingam', params_lingam = {'random_state': 2})
bn.plot(model)
bn.plot(model, edge_label='logp')

# Compute edge strength with the chi_square test statistic
model = bn.independence_test(model, df, prune=True)

# Plot
# bn.plot(model, params_static={'dpi': 100, 'figsize': (15, 10), 'font_size': 8, 'arrowsize': 15, 'arrowsize': 10, 'minscale': 1, 'maxscale': 5}, node_size=1000)
bn.plot(model)
bn.plot(model, edge_label='logp');
# bn.plot(model, output='interactive')


dotgraph = bn.plot(model, output='graphviz')
dotgraph
# Create pdf
if dotgraph is not None:
    	dotgraph.view(filename=r'c:/temp/dotgraph_bnlearn_ICALiNGAM')

dotgraph2 = bn.plot(model, edge_label='logp', output='graphviz')
dotgraph2

# Parameter learning
# model = bn.parameter_learning.fit(model, df)

# %% with pvalue
import bnlearn as bn

# df = bn.fetch(name='auto_mpg', as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='direct-lingam', params_lingam = {'random_state': 2})
# Compute edge strength with the chi_square test statistic
model2 = bn.independence_test(model, df, prune=False)

bn.plot(model)
dotgraph = bn.plot(model, output='graphviz')
dotgraph.view(filename=r'c:/temp/dotgraph_bnlearn_pvalue')

bn.plot(model2)
dotgraph = bn.plot(model2, output='graphviz')
dotgraph.view(filename=r'c:/temp/dotgraph_bnlearn_pvalue3')


# %%
import bnlearn as bn
import pandas as pd
from setgraphviz import setgraphviz
from causallearn.search.FCMBased.lingam.utils import make_dot
setgraphviz()

# Load example mixed dataset
# df = bn.fetch(name='auto_mpg', as_dataframe=True)

from causallearn.search.FCMBased import lingam
# model = lingam.ICALiNGAM()
model = lingam.DirectLiNGAM(random_state=2)
model.fit(df)

dotgraph=make_dot(model.adjacency_matrix_, labels=list(df.columns.values))
dotgraph.view(filename=r'c:/temp/dotgraph_DirectLiNGAM')


# %%
df = pd.read_fwf('http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data-original', header=None)
df.columns = ["mpg","cylinders","displacement","horsepower", "weight","acceleration","model_year","origin_car"]
df[["origin","car_name"]] = df["origin_car"].str.split("\t", expand=True)
df["origin"] = df["origin"].str.replace(".", "", regex=False).astype(int)
df["car_name"] = df["car_name"].str.strip('"')
df = df.drop(columns="origin_car")

df.dropna(inplace=True)
df.drop(['model year', 'origin', 'car name'], axis=1, inplace=True)


# %%
import numpy as np
import pandas as pd
import lingam
from lingam.utils import make_dot

import bnlearn as bn
df = bn.fetch(name='auto_mpg', as_dataframe=True)
labels = list(df.columns.values)


# To run causal discovery, we create a DirectLiNGAM object and call the fit method.
model = lingam.DirectLiNGAM(random_state=None)
model.fit(df)

# Using the causal_order_ properties,
# we can see the causal ordering as a result of the causal discovery.
print(model.causal_order_)

# Also, using the adjacency_matrix_ properties,
# we can see the adjacency matrix as a result of the causal discovery.
print(model.adjacency_matrix_)

make_dot(model.adjacency_matrix_, labels=labels)
bn.plot(model, output='interactive', edge_label='logp')


# %% issue #98
import numpy as np
import bnlearn as bn
import pandas as pd

# Original data
data = {
    "Engine Status": [0, 0, 0, 0, 0],
    "Speed": [0.25, 0.21, 0.25, 0.21, 0.21],
    "Status_Alpha": [0, 0, 0, 0, 0],
    "Alpha_Temp": [170, 170, 170, 170, 170],
    "Status_Beta": [0, 0, 0, 0, 0]
}

# Create DataFrame from original data
df = pd.DataFrame(data)

# Extend the dataset with 100 more random data points
np.random.seed(0)  # For reproducibility

# Generate random data
new_data = {
    "Engine Status": np.random.randint(0, 2, 100),  # Random integers 0 or 1
    "Speed": np.round(np.random.uniform(0.15, 0.30, 100), 2),  # Random floats between 0.15 and 0.30
    "Status_Alpha": np.random.randint(0, 2, 100),  # Random integers 0 or 1
    "Alpha_Temp": np.random.randint(160, 180, 100),  # Random integers between 160 and 180
    "Status_Beta": np.random.randint(0, 2, 100)  # Random integers 0 or 1
}

# Create new DataFrame
new_df = pd.DataFrame(new_data)

# Append new data to the original DataFrame
df = pd.concat([df, new_df], ignore_index=True)

continuous_columns = ['Engine Status', 'Speed', 'Status_Alpha', 'Alpha_Temp']
edges = [('Engine Status', 'Speed'),
         ('Status_Alpha', 'Alpha_Temp'),
         ('Status_Beta', 'Status_Alpha'),
         ('Engine Status', 'Status_Alpha')]

DAG = bn.make_DAG(edges)

# Discretize the continous columns
df_disc = bn.discretize(df, edges, continuous_columns, max_iterations=1)

# # Fit model based on DAG and discretize the continous columns
# model = bn.parameter_learning.fit(DAG, df_disc)

# Parameter learning
model = bn.parameter_learning.fit(DAG, df)


# Print CPDs
# CPD = bn.print_CPD(model)
bn.plot(model, output='static')

bn.plot(model, output='interactive')



# %% issue #93

import bnlearn as bn

# Load example mixed dataset
df = bn.fetch(name='titanic', as_dataframe=True)

# Convert to onehot
_, dfnum = bn.df2onehot(df)

# Structure learning
# model = bn.structure_learning.fit(dfnum, methodtype='cl', black_list=['Embarked','Parch','Name'], root_node='Survived', bw_list_method='nodes')
model = bn.structure_learning.fit(dfnum)

# Plot
G = bn.plot(model, output='static')

# Compute edge strength with the chi_square test statistic
model = bn.independence_test(model, dfnum, test='chi_square', prune=True)

# Plot
G = bn.plot(model, output='static')
# 'spring_layout', 'planar_layout', 'shell_layout', 'spectral_layout', 'pydot_layout', 'graphviz_layout', 'circular_layout', 'spring_layout', 'random_layout', 'bipartite_layout', 'multipartite_layout',
# bn.plot(model, output='interactive', pos=G['pos'])

# Parameter learning
model = bn.parameter_learning.fit(model, dfnum)

# Plot
G = bn.plot(model, output='interactive')


# %% compute causalities
import bnlearn as bn
# Load asia DAG
df = bn.fetch('asia', as_dataframe=True)
# print(tabulate(df.head(), tablefmt="grid", headers="keys"))
# print(df)

# Structure learning
model = bn.structure_learning.fit(df, scoretype='bic', methodtype='hc')
model = bn.structure_learning.fit(df, scoretype='k2', methodtype='hc')

# Plot the DAG
DAG = bn.plot(model, output='static')
bn.plot(model, output='interactive', node_color='#000000')

# Test for independence
model = bn.independence_test(model, df, prune=False)

# Plot the DAG
bn.plot(model, output='static', pos=DAG['pos'])
bn.plot(model, output='interactive', node_color='#000000')

# Print the CPDs
bn.print_CPD(model)
# Comparison

# Learn its parameters from data and perform the inference.
model_with_CPD = bn.parameter_learning.fit(model, df, methodtype='bayes')
model = bn.parameter_learning.fit(model, df, methodtype='bayes')
# Print the CPDs
bn.print_CPD(model_with_CPD)

# Nothing is changed for the DAG. Only the CPDs are estimated now.
bn.compare(model_with_CPD, model)

# Make inference
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1})
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1, 'bronc':1})
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1, 'bronc':1, 'xray':1})
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], do={'smoke': 1, 'bronc':1, 'xray':1})

# q4 = bn.inference.fit(model_with_CPD, variables=['bronc', 'lung'], evidence={'smoke': 1, 'xray': 0})
# q4 = bn.inference.fit(DAG, variables=['bronc','lung','xray'], evidence={'smoke':1})
q1 = bn.inference.fit(model_with_CPD, variables=['xray'], evidence={'smoke':1})

# pd.DataFrame(index=q4.variables, data=q4.values, columns=q4.variables)

# edges = [('Cloudy', 'Sprinkler'),
#          ('Cloudy', 'Rain'),
#          ('Sprinkler', 'Wet_Grass'),
#          ('Rain', 'Wet_Grass')]

# # Make the actual Bayesian DAG
# DAG = bn.make_DAG(edges)


# %% Police shooting
import bnlearn as bn
from datazets import datazets
df = datazets.get(url=r'https://raw.githubusercontent.com/washingtonpost/data-police-shootings/master/v2/fatal-police-shootings-data.csv', overwrite=True)
del df['id']
del df['name']
# del df['county']
# del df['state']
del df['date']
del df['agency_ids']
del df['latitude']
del df['longitude']
del df['race_source']

# dfhot, dfnum = bn.df2onehot(df, y_min=2)

# Impute missing values
df.isna().sum()
df = bn.impute.mice(df)
# df = df.dropna()
df.isna().sum()

# =============================================================================
# HNET
# =============================================================================
from hnet import hnet
hn = hnet()
hn.association_learning(df)
hn.plot()
hn.d3graph()

# =============================================================================
# BAYES
# =============================================================================
# Structure learning
DAG = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic-cg')

# Constrained based
# DAG = bn.structure_learning.fit(df, methodtype='cs')
# Set class node (endpoint)
# DAG = bn.structure_learning.fit(df, methodtype='tan', class_node='threat_type')

# Plot
G = bn.plot(DAG)
G = bn.plot(DAG, output='interactive')

# Structure learning
DAG = bn.independence_test(DAG, df, prune=True)

# Plot
G = bn.plot(DAG)
G = bn.plot(DAG, output='interactive')

# Parameter learning
model = bn.parameter_learning.fit(DAG, df)
# Plot
G = bn.plot(model)
graphiz = bn.plot(model, output='graphviz')
graphiz.view()
G = bn.plot(model, output='interactive')

# Make inference
q1 = bn.inference.fit(model, variables=['threat_type'], evidence={'flee_status': 'foot'})
q1 = bn.inference.fit(model, variables=['threat_type'], do={'flee_status': 'foot'})

q1 = bn.inference.fit(model, variables=['gender'], evidence={'threat_type': 'accident', 'armed_with': 'gun'})

# No connection in the DAG, thus the evidence should not influence the outcome
q1 = bn.inference.fit(model, variables=['body_camera'], evidence={'gender': 'male'})
q1 = bn.inference.fit(model, variables=['body_camera'], evidence={'armed_with': 'gun'})

print(q1)
print(q1.df)
# bn.print_CPD(model)

# Create test dataset
Xtest = bn.sampling(model, n=100)
G = bn.plot(model, output='mermaid')
G['mermaid']


# %%
import bnlearn as bn
# Load asia DAG
model = bn.fetch('asia')
# plot ground truth
G = bn.plot(model)

Gi = bn.plot(model, output='interactive')

bn.print_CPD(model)

# Lets create an example dataset with 100 samples and make inferences on the entire dataset.
df = bn.sampling(model, n=10000)


# %% issue plot static vs dynamic is different
import bnlearn as bn

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
model = bn.parameter_learning.fit(DAG, df)
# Print CPDs
CPD = bn.print_CPD(model)

bn.check_model(CPD)
bn.check_model(model)

bn.plot(model, output='interactive', params_interactive={'filepath': r'c:/temp/bnlearn.html'})
bn.plot(model, output='static')


# %% Issue 88 (fixed)
import pandas as pd
import numpy as np
# from pgmpy.inference import VariableElimination
# from pgmpy.models import BayesianNetwork, NaiveBayes
# from pgmpy.estimators import ExhaustiveSearch, HillClimbSearch, TreeSearch
# from pgmpy.factors.discrete import TabularCPD


import bnlearn as bn
import pandas as pd
import numpy as np

df = pd.DataFrame(np.random.random_integers(0, 2, (10, 4)), columns=['a', 'b', 'c', 'd'])
edges = [
    ('a', 'b'),
    ('a', 'c'),
    ('c', 'd'),
    ('b', 'd'),
]
DAG = bn.make_DAG(edges)
DAG = bn.parameter_learning.fit(DAG, df, methodtype='maximumlikelihood')

bn.predict(DAG, df, variables=['d'])

# %%
import bnlearn as bn

# Load example dataset
Xy_train = bn.fetch('titanic', as_dataframe=True)
Xy_train.drop(labels='Cabin', axis=1, inplace=True)
Xy_train = Xy_train.dropna(axis=0)

tarvar=['Survived']
model = bn.structure_learning.fit(Xy_train, methodtype='tan', class_node = 'Survived')
model = bn.parameter_learning.fit(model, Xy_train, methodtype='bayes', scoretype='bdeu')
y_train_pred = bn.predict(model, Xy_train, variables = tarvar)


# %% issue #84
# Load library
from pgmpy.factors.discrete import TabularCPD
import bnlearn as bn

# Create some edges, all starting from the same root node: A
edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
DAG = bn.make_DAG(edges, methodtype='naivebayes')

# Set CPDs
cpd_A = TabularCPD(variable='A', variable_card=3, values=[[0.3], [0.5], [0.2]])
print(cpd_A)
cpd_B = TabularCPD(variable='B', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_B)
cpd_C = TabularCPD(variable='C', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_C)
cpd_D = TabularCPD(variable='D', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_D)

DAG = bn.make_DAG(DAG, CPD=[cpd_A, cpd_B, cpd_C, cpd_D], checkmodel=True)
# Plot the CPDs as a sanity check
bn.print_CPD(DAG, checkmodel=True)
# Plot the DAG
bn.plot(DAG)


# %%
import bnlearn as bn

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
model = bn.parameter_learning.fit(DAG, df)
# Print CPDs
CPD = bn.print_CPD(model)

bn.check_model(CPD) # Input should be model
bn.check_model(model)

bn.plot(model, output='interactive', params_interactive={'filepath': r'c:/temp/bnlearn.html'})

# %%
import bnlearn as bn

# Example dataset
source=['Cloudy','Cloudy','Sprinkler','Rain']
target=['Sprinkler','Rain','Wet_Grass','Wet_Grass']
repeats=[1,2,1,3]

adjmat = bn.vec2adjmat(source, target, weights=repeats)

# Convert into sparse datamatrix
df = bn.vec2df(source, target, weights=repeats)
df = bn.adjmat2vec(adjmat)
# Make DAG
DAG = bn.make_DAG(list(zip(source, target)))
# Make plot
bn.plot(DAG, output='interactive', params_interactive={'filepath': r'c:/temp/bnlearn.html'})
# bn.plot(DAG, output='interactive')
# bn.plot(DAG, output='static')


# %% Import examples
import bnlearn as bn
df = bn.fetch(name='sprinkler', n=1000, as_dataframe=True)

DAG = bn.fetch('sprinkler')

# %% Working with continues data
import bnlearn as bn
df = bn.fetch(name='auto_mpg', as_dataframe=True)

edges = [
    ("cylinders", "displacement"),
    ("displacement", "model_year"),
    ("displacement", "weight"),
    ("displacement", "horsepower"),
    ("weight", "model_year"),
    ("weight", "mpg"),
    ("horsepower", "acceleration"),
    ("mpg", "model_year"),
]

# Create DAG based on edges
DAG = bn.make_DAG(edges)

# df_num = df.select_dtypes(include='float64').columns.values
continuous_columns = ["mpg", "displacement", "horsepower", "weight", "acceleration"]
# Discretize the continous columns
df_disc = bn.discretize(df, edges, continuous_columns, max_iterations=1)

# Fit model based on DAG and discretize the continous columns
model_mle = bn.parameter_learning.fit(DAG, df_disc)
# model_mle = bn.parameter_learning.fit(DAG, data_disc, methodtype="maximumlikelihood")

# Make plot
bn.plot(model_mle)
bn.plot(model_mle, output='interactive')
# bn.independence_test(model, df)

print(model_mle["model"].get_cpds("mpg"))

print("Weight categories: ", df_disc["weight"].dtype.categories)
evidence = {"weight": bn.discretize_value(df_disc["weight"], 3000.0)}
print(evidence)
print(bn.inference.fit(model_mle, variables=["mpg"], evidence=evidence))



# %%
import bnlearn as bn
shapes = [(10000, 37), (10000, 223), (10000, 8), (10000, 11), (10000, 32), (352, 3)]
for i, data in enumerate(['alarm', 'andes', 'asia', 'sachs', 'water', 'stormofswords']):
    print(data)
    df = bn.fetch(name=data, as_dataframe=True)
    # assert df.shape==shapes[i]


# %% Notebook example
# Example dataframe sprinkler_data.csv can be loaded with:
import bnlearn as bn
df = bn.fetch(as_dataframe=True)
# df = pd.read_csv('sprinkler_data.csv')
model = bn.structure_learning.fit(df)

# Set some colors to the edges and nodes
node_properties = bn.get_node_properties(model)
node_properties['Sprinkler']['node_color']='#FF0000'

edge_properties = bn.get_edge_properties(model)
edge_properties[('Cloudy', 'Rain')]['color']='#FF0000'
edge_properties[('Cloudy', 'Rain')]['weight']=5

G = bn.plot(model,
            node_properties=node_properties,
            edge_properties=edge_properties,
            output='interactive',
            params_interactive={'notebook': False},
            )

# G = bn.plot(model, output='interactive', params_interactive={'notebook': True}, node_properties=node_properties, edge_properties=edge_properties)

# %%
import bnlearn as bn
model = bn.fetch('asia')

# Make single inference
query = bn.inference.fit(model, variables=['lung', 'bronc', 'xray'], evidence={'smoke': 1})
print(query)
print(bn.query2df(query))

# Lets create an example dataset with 100 samples and make inferences on the entire dataset.
df = bn.sampling(model, n=10000)

# Each sample will be assesed and the states with highest probability are returned.
Pout = bn.predict(model, df, variables=['lung'])

print(Pout)
#     Cloudy  Rain         p
# 0        0     0  0.647249
# 1        0     0  0.604230
# ..     ...   ...       ...
# 998      0     0  0.604230
# 999      1     1  0.878049

# %%
import bnlearn as bn
model = bn.fetch('asia', with_cpt=True)
CPDs = bn.print_CPD(model)
CPDs.keys()
# dict_keys(['asia', 'bronc', 'dysp', 'either', 'lung', 'smoke', 'tub', 'xray'])
print(CPDs['smoke'])
#    smoke    p
# 0      0  0.5
# 1      1  0.5

print(model["model"].get_cpds('asia'))
print(model["model"].get_cpds(np.array(list(CPDs.keys()))[1]))

# %% Issue 65: return (fig, ax)
import bnlearn as bn
model = bn.fetch('sprinkler', with_cpt=True)
df = bn.sampling(model, n=1000, methodtype='bayes')
fig = bn.plot(model, params_static={'visible': True})
fig2 = bn.plot(model, output='interactive')


# %% Issue Mail:
# from pgmpy.models import BayesianNetwork

# # create instance
# hd_bn = BayesianNetwork()

# # create dag
# hd_bn.add_edges_from(hd_edges)

# # structure score
# print(f'K2 score: {structure_score(hd_bn,bn_df,scoring_method="k2")}')
# print(f'BDeu score: {metrics.structure_score(hd_bn,bn_df,scoring_method="bdeu")}')
# print(f'BDS score: {metrics.structure_score(hd_bn,bn_df,scoring_method="bds")}')
# print(f'BIC score: {metrics.structure_score(hd_bn,bn_df,scoring_method="bic")}')

# K2 score: -3469.9237414747818
# BDeu score: -3501.3510316331763
# BDS score: -3579.8380555853423
# BIC score: -3616.8520164722863

# %% Issue #60: Floating Point Errors.
import bnlearn as bn

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
model = bn.parameter_learning.fit(DAG, df)
# Print CPDs
CPD = bn.print_CPD(model)

bn.check_model(CPD) # Input should be model
bn.check_model(model)

bn.plot(model, output='interactive')

# %%
import bnlearn as bn
# print(bn.__version__)
# print(dir(bn.structure_learning))
# print(dir(bn.parameter_learning))
# print(dir(bn.inference))

# %%
# Load asia DAG
df = bn.fetch(name='asia', as_dataframe=True)
# Structure learning of sampled dataset
model = bn.structure_learning.fit(df)
# Make plot
G = bn.plot(model)
G = bn.plot(model, output='interactive')

# %% Issue MAIL: Store CPDs after printing.
import bnlearn as bn

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
model = bn.parameter_learning.fit(DAG, df)

# Print CPDs
CPD = bn.print_CPD(model)

from tabulate import tabulate
print(tabulate(CPD['Cloudy'], tablefmt="grid", headers="keys"))


# %% Issue 37
import bnlearn as bn
# Load example DataFrame
df_as = bn.fetch('titanic', as_dataframe=True)
dfhot, dfnum = bn.df2onehot(df_as)
# Train model
model_as = bn.structure_learning.fit(dfnum, methodtype='hc', scoretype='bic')
model_as_p = bn.parameter_learning.fit(model_as, dfnum, methodtype='bayes')
# Do the inference
query = bn.inference.fit(model_as_p, variables=['Sex', 'Parch', 'Embarked'], evidence={'Survived':0, 'Pclass':1}, to_df=True, plot=True)
print(query.text)

print(query)
print(query.df)
bn.query2df(query)
bn.query2df(query, variables=['Sex'])


query = bn.inference.fit(model_as_p, variables=['Sex'], evidence={'Survived':0, 'Pclass':1}, plot=True)
query = bn.inference.fit(model_as_p, variables=['Parch'], evidence={'Survived':0, 'Pclass':1}, plot=False)


# %% Issue 57

import bnlearn as bn

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges, methodtype='markov')
model = bn.parameter_learning.fit(DAG, df, methodtype='bayes')

# Sampling
df = bn.sampling(model, n=100, methodtype='gibbs')

# Print CPDs
bn.print_CPD(model)

# Plot
bn.plot(model)


# %%
import bnlearn as bn
model = bn.fetch('water')
# Sampling
df = bn.sampling(model, n=1000, methodtype='bayes')


# %% Naive Bayesian model
import bnlearn as bn
df = bn.fetch('random_discrete', as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='nb', root_node="B", n_jobs=1)
model = bn.structure_learning.fit(df, methodtype='hc', n_jobs=1)
model = bn.structure_learning.fit(df, methodtype='cs', n_jobs=1)
model = bn.structure_learning.fit(df, methodtype='cl', n_jobs=1)
model = bn.structure_learning.fit(df, methodtype='tan', root_node="A", class_node="B", n_jobs=1)
model = bn.structure_learning.fit(df, methodtype='ex', n_jobs=1)
model = bn.independence_test(model, df, prune=True)
# Plot
bn.plot(model)


# %%
# from pgmpy.estimators import BayesianEstimator
# from pgmpy.utils import get_example_model
# from pgmpy.models import BayesianNetwork
# model = get_example_model('alarm')
# df = model.simulate(int(1e4))

# new_model = BayesianNetwork(model.edges())
# cpds = BayesianEstimator(new_model, df).get_parameters(prior_type='dirichlet', pseudo_counts=1)
# new_model.add_cpds(*cpds)

# %% LOAD BIF FILE
import bnlearn as bn
DAG = bn.fetch('water')
# Sampling
df = bn.sampling(DAG, n=1000)
# Parameter learning
model = bn.parameter_learning.fit(DAG, df, scoretype='bdeu', smooth=None)

# %%
import bnlearn as bn
df = bn.fetch('asia', as_dataframe=True)
model = bn.structure_learning.fit(df)
bn.plot(model)
bn.plot(model, params_static={'layout':'spectral_layout'})
bn.plot(model, params_static={'layout':'planar_layout'})
bn.plot(model, params_static={'layout':'kamada_kawai_layout'})
bn.plot(model, params_static={'layout':'spring_layout'})
bn.plot(model, params_static={'layout':'circular_layout', "figsize": (15, 10)})


# %%

# Load example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges, methodtype='bayes')
model = bn.parameter_learning.fit(DAG, df)
bn.print_CPD(DAG)

model = bn.parameter_learning.fit(DAG, df)
bn.print_CPD(model)
bn.plot(model)

# %%
import bnlearn as bn

# Example dataset
source=['Cloudy','Cloudy','Sprinkler','Rain']
target=['Sprinkler','Rain','Wet_Grass','Wet_Grass']
weights=[1,2,1,3]

# Convert into sparse datamatrix
df = bn.vec2df(source, target, weights=weights)
# Make DAG
DAG = bn.make_DAG(list(zip(source, target)))
# Make plot
bn.plot(DAG, output='interactive')
bn.plot(DAG, output='static')


# %%
import bnlearn as bn

raw = bn.fetch('stormofswords', as_dataframe=True)
# Convert raw data into sparse datamatrix
df = bn.vec2adjmat(raw['source'], raw['target'], raw['weight'])
# df = bn.vec2df(raw['source'], raw['target'], raw['weight'])
# Make the actual Bayesian DAG
DAG = bn.make_DAG(list(zip(raw['source'], raw['target'])))
# Make plot
bn.plot(DAG, output='interactive')
bn.plot(DAG, output='static')

# Parameter learning
model = bn.parameter_learning.fit(DAG, df)
# Structure learning
DAG_learned = bn.structure_learning.fit(df.iloc[:, 0:50])
# Keep only significant edges
DAG_learned = bn.independence_test(DAG_learned, df, prune=True)
# Plot
bn.plot(DAG_learned, output='interactive')

fig_properties = bn.plot(model, params_static={'layout':'spectral_layout'})
fig_properties = bn.plot(model, params_static={'layout':'planar_layout'})
fig_properties = bn.plot(model, params_static={'layout':'kamada_kawai_layout', 'figsize':(25,15)})
fig_properties = bn.plot(model, params_static={'layout':'spring_layout'})
fig_properties = bn.plot(model, params_static={'layout':'circular_layout'})


# Generate some data based on DAG
# df1 = bn.sampling(model, n=1000)
# Make predictions
# print(query)
query = bn.inference.fit(DAG, variables=['Grenn'], evidence={'Aemon': 1, 'Samwell': 1})
print(query)
query.df

# %%
import bnlearn as bn
df = bn.fetch(as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='tan', root_node='Cloudy', class_node='Rain')
bn.plot(model)
bn.plot(model, output='static', node_size=10)


# %% Check the stochastic component of bnlearn
DAG = bn.fetch('sprinkler')
df = bn.fetch('sprinkler', as_dataframe=True)
adjmats = []

for i in range(0, 10):
    # print(i)
    df = bn.sampling(DAG, n=10000)
    model = bn.structure_learning.fit(df)
    # df = bn.fetch(as_dataframe=True)
    # model = bn.structure_learning.fit(df)
    adjmats.append(model['adjmat'].values.ravel())

adjmats = np.array(adjmats)
adjmat = (adjmats[:, None, :] != adjmats).sum(2)

print(adjmat.sum(axis=0))
# print(adjmat.sum(axis=1))


# %% LOAD BIF FILE

# Example 1: Plot the TRUE DAG
DAG_1 = bn.fetch('sprinkler')
graph = bn.plot(DAG_1)

graph = bn.plot(DAG_1, params_static={'layout':'kamada_kawai_layout'})
graph = bn.plot(DAG_1, params_static={'layout':'spring_layout'})


# Example 2: Download small spinkler example with 1000 samples
df = bn.fetch('sprinkler', as_dataframe=True)
DAG_2 = bn.structure_learning.fit(df)
bn.plot(DAG_2, pos=graph['pos'])

# Example 3: Generate Download small spinkler example with 5000 samples
df = bn.sampling(DAG_1, n=5000)
DAG_3 = bn.structure_learning.fit(df)
bn.plot(DAG_3, pos=graph['pos'])


# %% LOAD BIF FILE
DAG = bn.fetch('water')
# Sampling
df = bn.sampling(DAG, n=1000)
# Parameter learning
model = bn.parameter_learning.fit(DAG, df)
print(len(model['model_edges']))
# G = bn.plot(model)

# Test for independence
model1 = bn.independence_test(model, df, prune=False)
# bn.plot(model1, pos=G['pos']);
print(len(model1['model_edges']))
print(model1['independence_test'].shape)

# Test for independence
model2 = bn.independence_test(model, df, prune=True)
# bn.plot(model2, pos=G['pos']);
print(len(model2['model_edges']))
print(model2['independence_test'].shape)


assert model['model_edges']==model1['model_edges']
assert len(model1['model_edges'])==model1['independence_test'].shape[0]
assert len(model2['model_edges'])==model2['independence_test'].shape[0]
assert len(model2['model_edges'])<len(model1['model_edges'])
assert len(model2['model_edges'])<len(model['model_edges'])

# Plot
G = bn.plot(model1, output='interactive')
G = bn.plot(model2, output='static')


# %% Adjust some edge properties
# Load asia DAG
df = bn.fetch(name='sprinkler', as_dataframe=True)
# Structure learning of sampled dataset
model = bn.structure_learning.fit(df)
# Compute edge strength with the chi_square test statistic
model = bn.independence_test(model, df, test='chi_square', prune=True)
# Make plot
bn.plot(model)
bn.plot(model, output='interactive', params_interactive={'filepath': r'c:/temp/output.html'})

# %% Adjust some edge properties
# Load asia DAG
df = bn.fetch(name='asia', as_dataframe=True)
# Structure learning of sampled dataset
model = bn.structure_learning.fit(df, root_node='bronc')
# Make plot
G = bn.plot(model)

# Compute associations with the chi_square test statistic
model1 = bn.independence_test(model, df, test='chi_square', prune=True)
# Make plot
bn.plot(model1, pos=G['pos'])

# Compute associations with the chi_square test statistic
model2 = bn.independence_test(model, df, test='chi_square', prune=True)
# Make plot
bn.plot(model2, pos=G['pos'])


# %%
# edges=list(model['model_edges'])

# hn = hnet(multtest='holm', white_list=np.unique(edges))
# hn.association_learning(df)

# adjmat = hn.results['simmatP_cat'].copy()
# adjmat = hn.results['simmatLogP_cat'].copy()
# adjmat = adjmat.iloc[:, ismember(model['adjmat'].columns.values, adjmat.columns.values)[1]]
# adjmat = adjmat.iloc[ismember(model['adjmat'].index.values, adjmat.index.values)[1], :]
# adjmat = adjmat *model['adjmat']

# assert np.all(model['adjmat'].index.values==adjmat.index.values)
# assert np.all(model['adjmat'].columns.values==adjmat.columns.values)

# model['adjmat'] = adjmat
# # edge_properties = bn.get_edge_properties(model)
# G = bn.plot(model)


# scores = correlation_score(model['model'], df, test="chi_square", significance_level=0.05, return_summary=True)
# f1score = correlation_score(model['model'], df, test="log_likelihood", significance_level=0.05, return_summary=False)
# structure_score(model['model'], df, scoring_method='bic')


# edges=list(model['model_edges'])


# for edge in edges:
#     P=[]
#     print(edge)
#     uiyc = df[edge[1]].unique()
#     uiyc = uiyc[uiyc>0]

#     uicats = df[edge[0]].unique()
#     uicats = uicats[uicats>0]
#     for uicat in uicats:
#         for y in uiyc:
#             outtest = _prob_hypergeo(df[edge[0]]==uicat, df[edge[1]]==y)
#             print(outtest)
#             P.append(outtest['P'])


# y = df['Survived'].values
# out = hn.enrichment(df, y)


# # plot static
# G = bn.plot(model)


# %%
# %% Hypergeometric test


# def _prob_hypergeo(datac, yc):
#     """Compute hypergeometric Pvalue.

#     Description
#     -----------
#     Suppose you have a lot of 100 floppy disks (M), and you know that 20 of them are defective (n).
#     What is the prbability of drawing zero to 2 floppy disks (N=2), if you select 10 at random (N).
#     P=hypergeom.sf(2,100,20,10)

#     """
#     P = np.nan
#     logP = np.nan
#     M = len(yc)  # Population size: Total number of samples, eg total number of genes; 10000
#     n = np.sum(datac)  # Number of successes in population, known in pathway, eg 2000
#     N = np.sum(yc)  # sample size: Random variate, eg clustersize or groupsize, over expressed genes, eg 300
#     X = np.sum(np.logical_and(yc, datac.values)) - 1  # Let op, de -1 is belangrijk omdatje P<X wilt weten ipv P<=X. Als je P<=X doet dan kan je vele false positives krijgen als bijvoorbeeld X=1 en n=1 oid

#     # Do the hypergeo-test
#     if np.any(yc) and (X>0):
#         P = hypergeom.sf(X, M, n, N)
#         logP = hypergeom.logsf(X, M, n, N)

#     # Store
#     out = {}
#     out['category_label']=datac.name
#     out['P']=P
#     out['logP']=logP
#     out['overlap_X']=X
#     out['popsize_M']=M
#     out['nr_succes_pop_n']=n
#     out['samplesize_N']=N
#     out['dtype']='categorical'
#     return(out)


# %% Naive Bayesian model
df = bn.fetch('random_discrete', as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='naivebayes', root_node="B")
model = bn.independence_test(model, df, prune=True)
# Plot
bn.plot(model)

# %% Naive Bayesian model
from pgmpy.factors.discrete import TabularCPD
import bnlearn as bn

edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
DAG = bn.make_DAG(edges, methodtype='naivebayes')
bn.plot(DAG)

cpd_A = TabularCPD(variable='A', variable_card=3, values=[[0.3], [0.5], [0.2]])
print(cpd_A)
cpd_B = TabularCPD(variable='B', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_B)
cpd_C = TabularCPD(variable='C', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_C)
cpd_D = TabularCPD(variable='D', variable_card=2, values=[[0.4, 0.9], [0.6, 0.1]], evidence=['A'], evidence_card=[2])
print(cpd_D)

DAG = bn.make_DAG(DAG, CPD=[cpd_A, cpd_B, cpd_C, cpd_D], checkmodel=True)
bn.print_CPD(DAG, checkmodel=True)

# %% Adjust some edge properties

# Load asia DAG
df = bn.fetch(name='asia', as_dataframe=True)
# Structure learning of sampled dataset
model = bn.structure_learning.fit(df)
# plot static
G = bn.plot(model)
# Compute associations with the chi_square test statistic
model = bn.independence_test(model, df)

# Set some edge properties
edge_properties = bn.get_edge_properties(model)
edge_properties['either', 'xray']['color']='#8A0707'
edge_properties['either', 'xray']['weight']=4
edge_properties['bronc', 'dysp']['weight']=10
edge_properties['bronc', 'dysp']['color']='#8A0707'

# Set some node properties
node_properties = bn.get_node_properties(model)
node_properties['xray']['node_color']='#8A0707'
node_properties['xray']['node_size']=20

# Plot
params_static={'edge_alpha': 0.6, 'arrowstyle': '->', 'arrowsize': 60}
bn.plot(model, output='static', node_properties=node_properties, edge_properties=edge_properties, params_static=params_static)
# bn.plot(model, output='interactive', node_properties=node_properties, edge_properties=edge_properties, params_static=params_static);

# %% TAN : Tree-augmented Naive Bayes (TAN)
# https://pgmpy.org/examples/Structure%20Learning%20with%20TAN.html
# https://pgmpy.org/models/naive.html

df = bn.fetch(as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='tan', root_node='Cloudy', class_node='Rain')
bn.plot(model)
bn.plot(model, output='interactive', node_size=10)


# %% Coloring networks

# Load example dataset
df = bn.fetch(name='asia', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)

node_properties = bn.get_node_properties(model)
# model = bn.get_node_properties(model, node_size=100)

# Set color
node_properties['xray']['node_color']='#8A0707'
node_properties['xray']['node_size']=50
bn.plot(model, output='static')
bn.plot(model, output='static', node_properties=node_properties)
bn.plot(model, output='static', node_properties=node_properties, params_static={'font_color': '#8A0707'})
bn.plot(model, output='static', params_static={'width': 15, 'height': 8, 'font_size': 14, 'font_family': 'times new roman', 'alpha': 0.8, 'node_shape': 'o', 'facecolor': 'white', 'font_color': 'r'})
bn.plot(model, output='static', node_color='#8A0707', node_size=800, params_static={'width': 15, 'height': 8, 'font_size': 14, 'font_family': 'times new roman', 'alpha': 0.8, 'node_shape': 'o', 'facecolor': 'white', 'font_color': '#000000'})

# Add some parameters for the interactive plot
node_properties = bn.get_node_properties(model)
node_properties['xray']['node_color']='#8A0707'
node_properties['xray']['node_size']=50
bn.plot(model, output='interactive')
bn.plot(model, output='interactive', node_properties=node_properties)
bn.plot(model, output='interactive', node_color='#8A0707')
bn.plot(model, output='interactive', node_size=5)
bn.plot(model, output='interactive', node_properties=node_properties, node_size=20)
bn.plot(model, output='interactive', params_interactive={'height': '800px', 'width': '70%', 'layout': None, 'bgcolor': '#0f0f0f0f'})


# %% Save and load trained models
# Import example
df = bn.fetch(name='asia', as_dataframe=True)
# Learn structure
model = bn.structure_learning.fit(df, methodtype='tan', class_node='lung')
# Save model
bn.save(model, filepath='bnlearn_model', overwrite=True)
# Load model
model = bn.load(filepath='bnlearn_model')


# %% CHECK DIFFERENCES PGMPY vs. BNLEARN

from pgmpy.estimators import ExhaustiveSearch, HillClimbSearch, TreeSearch
from pgmpy.models import BayesianNetwork, NaiveBayes
from pgmpy.inference import VariableElimination

df=bn.fetch(name='andes', as_dataframe=True)

# PGMPY
est = TreeSearch(df)
dag = est.estimate(estimator_type="tan", class_node='DISPLACEM0')
bnq = BayesianNetwork(dag.edges())
bnq.fit(df, estimator=None)  # None means maximum likelihood estimator
bn_infer = VariableElimination(bnq)
q = bn_infer.query(variables=['DISPLACEM0'], evidence={'RApp1': 1})
print(q)

# BNLEARN
model = bn.structure_learning.fit(df, methodtype='tan', class_node='DISPLACEM0', scoretype='bic')
model_bn = bn.parameter_learning.fit(model, df, methodtype='ml')  # maximum likelihood estimator
query=bn.inference.fit(model_bn, variables=['DISPLACEM0'], evidence={'RApp1': 1})

# DAG COMPARISON
assert np.all(model_bn['adjmat']==model['adjmat'])
assert dag.edges()==model['model'].edges()
assert dag.edges()==model['model_edges']

# COMPARE THE CPDs names
qbn_cpd = []
bn_cpd = []
for cpd in bnq.get_cpds(): qbn_cpd.append(cpd.variable)
for cpd in model_bn['model'].get_cpds(): bn_cpd.append(cpd.variable)

assert len(bn_cpd)==len(qbn_cpd)
assert np.all(np.isin(bn_cpd, qbn_cpd))

# COMPARE THE CPD VALUES
nr_diff = 0
for cpd_bnlearn in model_bn['model'].get_cpds():
    for cpd_pgmpy in bnq.get_cpds():
        if cpd_bnlearn.variable==cpd_pgmpy.variable:
            assert np.all(cpd_bnlearn.values==cpd_pgmpy.values)
            # if not np.all(cpd_bnlearn.values==cpd_pgmpy.values):
            # print('%s-%s'%(cpd_bnlearn.variable, cpd_pgmpy.variable))
            # print(cpd_bnlearn)
            # print(cpd_pgmpy)
            # nr_diff=nr_diff+1
            # input('press enter to see the next difference in CPD.')


# %% Example of interactive plotting

# Import example
df = bn.fetch(name='asia', as_dataframe=True)

# Do the tan learning
est = TreeSearch(df)
dag = est.estimate(estimator_type="tan", class_node='lung')

# And now with bnlearn
model = bn.structure_learning.fit(df, methodtype='tan', class_node='lung')

# Compare results
assert dag.edges()==model['model'].edges()
assert list(dag.edges())==model['model_edges']

# from pgmpy.inference import VariableElimination
# bnp = BayesianNetwork(dag.edges())
# bn_infer = VariableElimination(bnp)
# bnp.fit(df)
# a = bn_infer.query(variables=['Target'], evidence={'X':'c'})
# print(a)

# %% Example of interactive plotting

# Load example dataset
df = bn.fetch(name='asia', as_dataframe=True)

# Structure learning
model = bn.structure_learning.fit(df)

model = bn.independence_test(model, df)

bn.plot(model, output='static', node_size=800)

# Add some parameters for the interactive plot
bn.plot(model, output='interactive', node_size=10, params_interactive={'height': '600px'})

# Add more parameters for the interactive plot
bn.plot(model, output='interactive', node_size=10, params_interactive={'height': '800px', 'width': '70%', 'notebook': False, 'heading': 'bnlearn causal diagram', 'layout': None, 'font_color': False, 'bgcolor': '#ffffff'})

# %% TAN : Tree-augmented Naive Bayes (TAN)
# https://pgmpy.org/examples/Structure%20Learning%20with%20TAN.html

df = bn.fetch(as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df)
# bn.plot(model)
bn.plot(model, output='interactive')
# bn.plot(model, output='interactive', params = {'height':'800px'})


# %% Large dataset
df=pd.read_csv('c:/temp/features.csv')
model = bn.structure_learning.fit(df.iloc[:, 0:1000], methodtype='cl', root_node='21')
model = bn.structure_learning.fit(df.iloc[:, 0:100], methodtype='cs')
bn.plot(model)

# %% White_list edges
DAG = bn.fetch('asia')
# plot ground truth
df = bn.sampling(DAG, n=1000)

# Structure learning with black list
model = bn.structure_learning.fit(df, methodtype='hc', white_list=[('tub', 'lung'), ('smoke', 'bronc')], bw_list_method='edges')
bn.plot(model)
model = bn.structure_learning.fit(df, methodtype='hc', white_list=['tub', 'lung', 'smoke', 'bronc'], bw_list_method='nodes')
bn.plot(model)
model = bn.structure_learning.fit(df, methodtype='hc')
bn.plot(model, node_color='#000000')


# %% TAN : Tree-augmented Naive Bayes (TAN)
# https://pgmpy.org/examples/Structure%20Learning%20with%20TAN.html

df = bn.fetch(as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df, methodtype='tan', root_node='Cloudy', class_node='Rain')
bn.plot(model)
bn.plot(model, output='interactive', node_size=10)

# %% Download example
examples = ['titanic', 'sprinkler', 'alarm', 'andes', 'asia', 'sachs', 'water', 'miserables']
for example in examples:
    df = bn.fetch(name=example, as_dataframe=True)
    # assert ~df.empty

# %%
df = bn.fetch(as_dataframe=True)
model = bn.structure_learning.fit(df)
model = bn.structure_learning.fit(df, methodtype='hc')

# %% Predict
df = bn.fetch('asia', as_dataframe=True)
edges = [('smoke', 'lung'),
         ('smoke', 'bronc'),
         ('lung', 'xray'),
         ('bronc', 'xray')]


# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges, methodtype='bayes')
model = bn.parameter_learning.fit(DAG, df)
# Generate some data based on DAG
df = bn.sampling(model, n=1000)
# Make predictions
Pout = bn.predict(model, df, variables=['bronc', 'xray'])
# query = bnlearn.inference.fit(model, variables=['bronc','xray'], evidence=evidence, to_df=False)
# print(query)


# %% topological sort example
edges = [('1', '2'),
         ('1', '3'),
         ('2', '4'),
         ('2', '3'),
         ('3', '4'),
         ('3', '5'),
         ]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
# Plot
bn.plot(DAG, node_size=2000)
# Topological ordering
bn.topological_sort(DAG)

bn.topological_sort(DAG, '3')

# %%
DAG = bn.fetch('sprinkler')

bn.topological_sort(DAG, 'Rain')
bn.topological_sort(DAG)

# Different inputs
bn.topological_sort(DAG['adjmat'], 'Rain')
bn.topological_sort(bn.adjmat2vec(DAG['adjmat']), 'Rain')

# %%

DAG = bn.fetch('sprinkler')
df = bn.sampling(DAG, n=1000)
model = bn.structure_learning.fit(df, methodtype='chow-liu', root_node='Wet_Grass')
G = bn.plot(model)
bn.topological_sort(model, 'Rain')

# %%
# Example dataframe sprinkler_data.csv can be loaded with:
df = bn.fetch(as_dataframe=True)
# df = pd.read_csv('sprinkler_data.csv')
model = bn.structure_learning.fit(df)
G = bn.plot(model)

# %% Load example dataframe from sprinkler
DAG = bn.fetch('sprinkler')
df = bn.sampling(DAG, n=1000)

# Structure learning
model = bn.structure_learning.fit(df)
# Plot
node_properties = bn.get_node_properties(model)
G = bn.plot(model)
model_hc_bic = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')

node_properties['Cloudy']['node_size']=2000
node_properties['Cloudy']['node_color']='r'
G = bn.plot(model, node_properties=node_properties)

# %% Chow-Liu algorithm
DAG = bn.fetch('sprinkler')
df = bn.sampling(DAG, n=1000)

# Structure learning
model_hc_bic = bn.structure_learning.fit(df, methodtype='cl', root_node='Cloudy')
G = bn.plot(model)

# %% Load example dataframe from sprinkler
DAG = bn.fetch('alarm')
to_vector = bn.adjmat2vec(DAG['adjmat'])
to_adjmat = bn.vec2adjmat(to_vector['source'], to_vector['target'])

# %% Load example dataframe from sprinkler
df = bn.fetch('sprinkler', as_dataframe=True)
# Structure learning
model = bn.structure_learning.fit(df)
# Plot
G = bn.plot(model)

model_hc_bic = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')

# %% Try all methods vs score types
df = bn.fetch(as_dataframe=True)

model_hc_bic = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
model_hc_k2 = bn.structure_learning.fit(df, methodtype='hc', scoretype='k2')
model_hc_bdeu = bn.structure_learning.fit(df, methodtype='hc', scoretype='bdeu')
model_ex_bic = bn.structure_learning.fit(df, methodtype='ex', scoretype='bic')
model_ex_k2 = bn.structure_learning.fit(df, methodtype='ex', scoretype='k2')
model_ex_bdeu = bn.structure_learning.fit(df, methodtype='ex', scoretype='bdeu')
model_cs_k2 = bn.structure_learning.fit(df, methodtype='cs', scoretype='k2')
model_cs_bdeu = bn.structure_learning.fit(df, methodtype='cs', scoretype='bdeu')
model_cl = bn.structure_learning.fit(df, methodtype='cl', root_node='Cloudy')

G = bn.plot(model_hc_bic)

bn.compare(model_hc_bic, model_cl, pos=G['pos'])

# %% Example with dataset
DAG = bn.fetch('sprinkler')
# Print cpds
bn.print_CPD(DAG)
# plot ground truth
G = bn.plot(DAG)
df = bn.sampling(DAG, n=100)

# %% Inference using custom DAG
# Load asia DAG
df = bn.fetch('asia', as_dataframe=True)
# from tabulate import tabulate
# print(tabulate(df.head(), tablefmt="grid", headers="keys"))
print(df)

edges = [('smoke', 'lung'),
         ('smoke', 'bronc'),
         ('lung', 'xray'),
         ('bronc', 'xray')]

# edges = [('smoke', 'xray'),
# ('bronc', 'lung')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
bn.save(DAG, overwrite=True)
DAG1 = bn.load()

# Plot the DAG
bn.plot(DAG1)
# Print the CPDs
bn.print_CPD(DAG)

# Sampling
# df_sampling = bn.sampling(DAG, n=1000)

# Learn its parameters from data and perform the inference.
DAG = bn.parameter_learning.fit(DAG, df)
# Print the CPDs
bn.print_CPD(DAG)

# Sampling
df_sampling = bn.sampling(DAG, n=1000)

# Make inference
q1 = bn.inference.fit(DAG, variables=['lung'], evidence={'smoke': 1})
q2 = bn.inference.fit(DAG, variables=['bronc'], evidence={'smoke': 1})
q3 = bn.inference.fit(DAG, variables=['lung'], evidence={'smoke': 1, 'bronc': 1})
q4 = bn.inference.fit(DAG, variables=['bronc', 'lung'], evidence={'smoke': 1, 'xray': 0})
q4 = bn.inference.fit(DAG, variables=['bronc', 'lung'], evidence={'smoke': 0, 'xray': 0})

bn.topological_sort(DAG)

bn.query2df(q4)

# DAGmle = bn.parameter_learning.fit(DAG, df, methodtype='maximumlikelihood')
# bn.print_CPD(DAGmle)
# bn.print_CPD(DAGbay)

# # Make inference
# q1 = bn.inference.fit(DAGmle, variables=['lung'], evidence={'smoke':1})
# q2 = bn.inference.fit(DAGmle, variables=['bronc'], evidence={'smoke':1})
# q3 = bn.inference.fit(DAGmle, variables=['lung'], evidence={'smoke':1, 'bronc':1})
# q4 = bn.inference.fit(DAGmle, variables=['bronc','lung'], evidence={'smoke':1, 'xray':0})

# bn.compare(DAGbay, DAGnew)
# bn.compare(DAGnew, DAGbay)

# %% predict

df = bn.sampling(DAG, n=100)
out = bn.predict(DAG, df, variables='bronc')
out = bn.predict(DAG, df, variables=['bronc', 'xray'])
out = bn.predict(DAG, df, variables=['bronc', 'xray', 'smoke'])

print('done\n\n')
print(out)

# %% compute causalities
# Load asia DAG
df = bn.fetch('asia', as_dataframe=True)
# print(tabulate(df.head(), tablefmt="grid", headers="keys"))
# print(df)

# Structure learning
model = bn.structure_learning.fit(df, scoretype='bic', methodtype='hc')
model = bn.structure_learning.fit(df, scoretype='k2', methodtype='hc')

# Plot the DAG
bn.plot(model, output='interactive', node_color='#000000')

# Test for independence
model = bn.independence_test(model, df, prune=False)

# Plot the DAG
bn.plot(model, output='interactive', node_color='#000000')
# Print the CPDs
bn.print_CPD(model)
# Comparison

# Learn its parameters from data and perform the inference.
model_with_CPD = bn.parameter_learning.fit(model, df, methodtype='bayes')
model = bn.parameter_learning.fit(model, df, methodtype='bayes')
# Print the CPDs
bn.print_CPD(model_with_CPD)

# Nothing is changed for the DAG. Only the CPDs are estimated now.
bn.compare(model_with_CPD, model)

# Make inference
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1})
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1, 'bronc':1})
q1 = bn.inference.fit(model_with_CPD, variables=['lung'], evidence={'smoke': 1, 'bronc':1, 'xray':1})

# q4 = bn.inference.fit(model_with_CPD, variables=['bronc', 'lung'], evidence={'smoke': 1, 'xray': 0})
# q4 = bn.inference.fit(DAG, variables=['bronc','lung','xray'], evidence={'smoke':1})
q1 = bn.inference.fit(model_with_CPD, variables=['xray'], evidence={'smoke':1})

# pd.DataFrame(index=q4.variables, data=q4.values, columns=q4.variables)

# %% Example compare networks
# Load asia DAG
DAG = bn.fetch('asia')
# plot ground truth
G = bn.plot(DAG)
# Sampling
df = bn.sampling(DAG, n=10000)

# Structure learning
model = bn.structure_learning.fit(df)
# Structure learning of sampled dataset
model_sl = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
# Plot based on structure learning of sampled data
bn.plot(model_sl, pos=G['pos'], output='interactive', params_interactive={'height': '800px'})
# Compare networks and make plot
bn.compare(model, model_sl, pos=G['pos'])


# Structure learning with black list
model_wl = bn.structure_learning.fit(df, methodtype='hc', white_list=['asia', 'tub', 'bronc', 'xray', 'smoke'], bw_list_method='edges')
bn.plot(model_wl, pos=G['pos'])

model_bl = bn.structure_learning.fit(df, methodtype='hc', black_list=['asia', 'tub'], bw_list_method='edges')
bn.plot(model_bl, pos=G['pos'])

# Compare models
bn.compare(model_bl, model_wl, pos=G['pos'])


# %% PARAMETER LEARNING
df = bn.fetch(as_dataframe=True)
DAG = bn.fetch('sprinkler', with_cpt=False)
model_update = bn.parameter_learning.fit(DAG, df)
bn.plot(model_update)

model_true = bn.fetch('sprinkler', with_cpt=True)

# %% Example with one-hot RAW dataset: sprinkler.
# Load processed data
DAG = bn.fetch('sprinkler')

# Read raw data and process
df_raw = bn.fetch(name='sprinkler', as_dataframe=True)
df = bn.df2onehot(df_raw)[1]
df.columns=df.columns.str.replace('_1.0', '')

# Learn structure
DAG = bn.structure_learning.fit(df)
# Learn CPDs
model = bn.parameter_learning.fit(DAG, df)
q1 = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})
q2 = bn.inference.fit(model, variables=['Wet_Grass', 'Rain'], evidence={'Sprinkler': 1})


q2.values
q2.variables
q2.state_names
q2.name_to_no
q2.no_to_name,

# %% LOAD BIF FILE
DAG = bn.fetch('asia')
# Sampling
df = bn.sampling(DAG, n=1000)
# Parameter learning
model = bn.parameter_learning.fit(DAG, df)
G = bn.plot(model)

# Test for independence
model1 = bn.independence_test(model, df, prune=False)
len(model1['model_edges'])
G = bn.plot(model1)

# Test for independence
model2 = bn.independence_test(model, df, prune=True)
len(model2['model_edges'])
G = bn.plot(model2)

# Plot
G = bn.plot(model)
G = bn.plot(model, output='interactive')
bn.print_CPD(model_update)


# %% INFERENCE
DAG = bn.fetch('sprinkler')
bn.plot(DAG)
q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})
q2 = bn.inference.fit(DAG, variables=['Wet_Grass', 'Rain'], evidence={'Sprinkler': 1})

print(q1)
print(q1.df)
print(q2)
print(q2.df)


# %% INFERENCE 2
DAG = bn.fetch('asia')
# DAG = bn.fetch('sprinkler')
bn.plot(DAG)
q1 = bn.inference.fit(DAG, variables=['lung'], evidence={'bronc': 1, 'smoke': 1})
q2 = bn.inference.fit(DAG, variables=['bronc', 'lung'], evidence={'smoke': 1, 'xray': 0, 'tub': 1})
q3 = bn.inference.fit(DAG, variables=['lung'], evidence={'bronc': 1, 'smoke': 1})

print(q1)
print(q1.df)
print(q2)
print(q2.df)


# %% Example with mixed dataset: titanic case
import bnlearn as bn
# Load example mixed dataset
df_raw = bn.fetch(name='titanic', as_dataframe=True)
# Convert to onehot
dfhot, dfnum = bn.df2onehot(df_raw)

dfnum.loc[0:50, 'Survived'] = 2
# Structure learning
# DAG = bn.structure_learning.fit(dfnum, methodtype='cl', black_list=['Embarked','Parch','Name'], root_node='Survived', bw_list_method='nodes')
DAG = bn.structure_learning.fit(dfnum, methodtype='hc', black_list=['Embarked', 'Parch', 'Name'], bw_list_method='edges')
# Plot
G = bn.plot(DAG)
G = bn.plot(DAG, output='interactive')
# Parameter learning
model = bn.parameter_learning.fit(DAG, dfnum)
# Make inference
q1 = bn.inference.fit(model, variables=['Survived'], evidence={'Sex': True, 'Pclass': True})
q2 = bn.inference.fit(model, variables=['Survived'], evidence={'Sex': 0})

print(q1)
print(q1.df)
# bn.print_CPD(model)

# Create test dataset
Xtest = bn.sampling(model, n=100)
# Predict the whole dataset
Pout = bn.predict(model, Xtest, variables=['Survived'])


# %%
DAG = bn.fetch('sprinkler', with_cpt=True)
# DAG = bn.fetch('asia')
bn.plot(DAG)
bn.print_CPD(DAG)

df = bn.sampling(DAG, n=1000)
vector = bn.adjmat2vec(DAG['adjmat'])
adjmat = bn.vec2adjmat(vector['source'], vector['target'])

# %%
import bnlearn as bn
from pgmpy.factors.discrete import TabularCPD

edges = [('A', 'E'),
         ('S', 'E'),
         ('E', 'O'),
         ('E', 'R'),
         ('O', 'T'),
         ('R', 'T')]

DAG = bn.make_DAG(edges)
bn.plot(DAG)


cpd_A = TabularCPD(variable='A', variable_card=3, values=[[0.3], [0.5], [0.2]])
print(cpd_A)
cpd_S = TabularCPD(variable='S', variable_card=2, values=[[0.6], [0.4]])
print(cpd_S)
cpd_E = TabularCPD(variable='E', variable_card=2,
                   values=[
                       [0.75, 0.72, 0.88, 0.64, 0.70, 0.90],
                       [0.25, 0.28, 0.12, 0.36, 0.30, 0.10]
                   ],
                   evidence=['A', 'S'],
                   evidence_card=[3, 2])
print(cpd_E)


DAG = bn.make_DAG(DAG, CPD=cpd_A, checkmodel=False)
bn.print_CPD(DAG, checkmodel=True)

# %% Create a simple DAG:
# Building a causal DAG

edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# DAG = bn.fetch('sprinkler')
DAG = bn.make_DAG(edges)
bn.plot(DAG)
bn.print_CPD(DAG)

# Cloudy
cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.3], [0.7]])
print(cpt_cloudy)

# Sprinkler
cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                           values=[[0.4, 0.9], [0.6, 0.1]],
                           evidence=['Cloudy'], evidence_card=[2])
print(cpt_sprinkler)

# Rain
cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                      values=[[0.8, 0.2], [0.2, 0.8]],
                      evidence=['Cloudy'], evidence_card=[2])
print(cpt_rain)

# Wet Grass
cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                           values=[[1, 0.1, 0.1, 0.01],
                                   [0, 0.9, 0.9, 0.99]],
                           evidence=['Sprinkler', 'Rain'],
                           evidence_card=[2, 2])
print(cpt_wet_grass)

# The make_DAG function will required a CPD for each node. If this is not the case, use the checkmodel=False
DAG = bn.make_DAG(DAG, CPD=cpt_cloudy, checkmodel=False)
DAG = bn.make_DAG(DAG, CPD=[cpt_cloudy, cpt_sprinkler], checkmodel=False)
DAG = bn.make_DAG(DAG, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass], checkmodel=True)
bn.print_CPD(DAG)

q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})

# %% Example from sphinx
# Import dataset
# Import the library

# Define the network structure
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)

bn.plot(DAG)


bn.print_CPD(DAG)

# Import the library

# Cloudy
cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.5], [0.5]])
print(cpt_cloudy)

# Sprinkler
cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                           values=[[0.5, 0.9],
                                   [0.5, 0.1]],
                           evidence=['Cloudy'], evidence_card=[2])
print(cpt_sprinkler)

# Rain
cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                      values=[[0.8, 0.2],
                              [0.2, 0.8]],
                      evidence=['Cloudy'], evidence_card=[2])
print(cpt_rain)

# Wet Grass
cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                           values=[[1, 0.1, 0.1, 0.01],
                                   [0, 0.9, 0.9, 0.99]],
                           evidence=['Sprinkler', 'Rain'],
                           evidence_card=[2, 2])
print(cpt_wet_grass)

DAG = bn.make_DAG(DAG, CPD=[cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass])


bn.print_CPD(DAG)


q1 = bn.inference.fit(DAG, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})


# %% Example to create a Bayesian Network, learn its parameters from data and perform the inference.


# Import example dataset
df = bn.fetch('sprinkler', as_dataframe=True)

# Define the network structure
edges = [('Cloudy', 'Sprinkler'),
         ('Cloudy', 'Rain'),
         ('Sprinkler', 'Wet_Grass'),
         ('Rain', 'Wet_Grass')]

# Make the actual Bayesian DAG
DAG = bn.make_DAG(edges)
# [BNLEARN] Bayesian DAG created.

# Print the CPDs
bn.print_CPD(DAG)
# [bn.print_CPD] No CPDs to print. Use bn.plot(DAG) to make a plot.

# Plot the DAG
bn.plot(DAG)

# Parameter learning on the user-defined DAG and input data using maximumlikelihood
DAGmle = bn.parameter_learning.fit(DAG, df, methodtype='maximumlikelihood')
DAGbay = bn.parameter_learning.fit(DAG, df, methodtype='bayes')

# Print the learned CPDs
bn.print_CPD(DAGmle)
bn.print_CPD(DAGbay)

# Make inference
q1 = bn.inference.fit(DAGmle, variables=['Wet_Grass', 'Cloudy', 'Sprinkler'], evidence={'Rain': 1})
q1 = bn.inference.fit(DAGmle, variables=['Cloudy', 'Wet_Grass', 'Sprinkler'], evidence={'Rain': 1})
q1 = bn.inference.fit(DAGbay, variables=['Wet_Grass'], evidence={'Rain': 1, 'Sprinkler': 0, 'Cloudy': 1})

print(q1.values)


# %%
