"""Tests for bn.compare(edge_colors=...) pass-through and bn.plot_stability()."""
import sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import bnlearn as bn

def truth_model():
    DAG = bn.fetch('sprinkler')
    return DAG

def test_compare_options():
    truth = truth_model()
    df = bn.sampling(truth, n=2000, seed=1)
    m = bn.structure_learning.fit(df, methodtype='hc', scoretype='bic')
    scores, diff = bn.compare(truth, m, showfig=True, confusion_matrix=False, title='My title',
                              edge_colors={'correct': '#2a7f3f', 'extra': '#c0392b', 'reversed': '#c0392b'}, layout='spring_layout')
    assert plt.gcf().axes[0].get_title() == 'My title'
    leg = [t.get_text() for t in plt.gca().get_legend().get_texts()]
    assert 'Correct edge' in leg
    plt.close('all')
    # unchanged default call, and the default params_static dict is not mutated
    bn.compare(truth, m, showfig=True, confusion_matrix=False); plt.close('all')
    try:
        bn.compare(truth, m, edge_colors={'bad': 'r'}); raise SystemExit('expected ValueError')
    except ValueError:
        pass
    plt.close('all')

def test_plot_stability():
    truth = truth_model()
    models = {}
    for name, n in [('n=200', 200), ('n=2000', 2000)]:
        runs = []
        for seed in range(4):
            df = bn.sampling(truth, n=n, seed=seed)
            runs.append(bn.structure_learning.fit(df, methodtype='cs'))
        models[name] = runs
    out = bn.plot_stability(models, truth, showfig=False)
    c = out['counts']
    assert len(c) == 8 and set(['correct', 'extra', 'missing', 'reversed', 'edges']) <= set(c.columns)
    assert (c['edges'] == c['correct'] + c['extra'] + c['reversed']).all()
    n_true = int(truth['adjmat'].sum().sum())
    assert (c['correct'] + c['missing'] + c['reversed'] == n_true).all()
    for metric in ['extra', 'missing', 'reversed', 'edges']:
        bn.plot_stability(models['n=2000'], truth, metric=metric, showfig=False)
    # truth against itself is perfect
    o = bn.plot_stability([truth], truth, showfig=False)
    assert o['counts'].loc[0, 'correct'] == n_true
    # single-model input forms should be accepted
    o2 = bn.plot_stability(truth, truth, showfig=False)
    assert o2['counts'].loc[0, 'correct'] == n_true
    o3 = bn.plot_stability({'single': truth}, truth, showfig=False)
    assert o3['counts'].loc[0, 'correct'] == n_true
    plt.close('all')
    try:
        bn.plot_stability(models, truth, metric='x'); raise SystemExit('expected ValueError')
    except ValueError:
        pass

if __name__ == '__main__':
    test_compare_options(); test_plot_stability(); print('all tests passed', bn.__version__)
