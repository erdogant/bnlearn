"""Strength of the edges in a network: bootstrap, averaged network, and conditional on the other parents."""
# ------------------------------------
# Name        : strength.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import copy
import itertools
import logging
logger = logging.getLogger("bnlearn")

import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.base import DAG, PDAG
from pgmpy.causal_discovery import ExpertKnowledge
from tqdm import tqdm

import bnlearn as bn
from bnlearn.CITests import run_test
from bnlearn.plot import normalize_independence_frame
from bnlearn.utils import default_ci_test, default_scoretype, infer_data_type, is_verbose, log_prefix, verbose_scope

_CI_TESTS = ('chi_square', 'g_sq', 'log_likelihood', 'freeman_tuckey', 'modified_log_likelihood', 'neyman', 'cressie_read', 'pearsonr', 'mixed')


# %% Bootstrap
def boot_strength(df, n_boot=200, n_samples=None, cpdag=True, seed=None, **kwargs):
    """Bootstrap the strength and the direction of every edge.

    Description
    -----------
    Rows are sampled with replacement and the structure is learned again, for n_boot times. The strength of an edge
    is the fraction of networks in which both variables are connected. The direction is the fraction of those
    networks in which the edge points from source to target. No true network is required.

    Data can often not tell the direction of an edge: A->B and B->A may have exactly the same score, and the
    direction that is returned by the search is then arbitrary. With cpdag=True, such edges count for one half in each direction.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    n_boot : int, (default: 200)
        Number of bootstrap samples.
    n_samples : int, (default: None)
        Number of rows in every bootstrap sample. None uses the number of rows in df.
    cpdag : bool, (default: True)
        True: Edges for which the direction can not be determined count for 0.5 in both directions. Directions that
        follow from black_list, white_list, fixed_edges or prior='cs' are kept.
        False: Use the direction as returned by structure learning.
        Not used for the LiNGAM methods, because these determine all directions.
    seed : int, (default: None)
        Random seed for the bootstrap samples.
    **kwargs
        Parameters for bn.structure_learning.fit(), such as methodtype and scoretype.

    Returns
    -------
    pd.DataFrame
        One row for each ordered pair of variables with the columns: source, target, strength, direction.
        The strongest edges come first. The direction is 0 for pairs that are never connected.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('asia', as_dataframe=True)
    >>> strength = bn.boot_strength(df, n_boot=100, methodtype='hc', scoretype='bic', seed=42)
    >>> print(strength.head())
    >>> # Network with only the edges that are stable
    >>> model = bn.averaged_network(strength)
    >>> bn.plot(model)

    References
    ----------
        * Friedman et al, Data Analysis with Bayesian Networks: A Bootstrap Approach, UAI, 1999

    """
    df, kwargs = _freeze_types(df, kwargs)
    rng = np.random.default_rng(seed)
    n_samples = n_samples or len(df)
    connected = None
    for _ in tqdm(range(n_boot), desc=log_prefix(), disable=not is_verbose()):
        sample = df.iloc[rng.integers(0, len(df), n_samples)].reset_index(drop=True)
        with verbose_scope('error'):
            adjmat = _directions(bn.structure_learning.fit(sample, **kwargs), cpdag, kwargs)
        connected = adjmat if connected is None else connected + adjmat

    present = connected + connected.T
    pairs = [(i, j) for i in connected.index for j in connected.columns if i != j]
    out = pd.DataFrame(pairs, columns=['source', 'target'])
    out['strength'] = [present.loc[i, j] / n_boot for i, j in pairs]
    out['direction'] = [connected.loc[i, j] / present.loc[i, j] if present.loc[i, j] > 0 else 0.0 for i, j in pairs]
    return out.sort_values(['strength', 'direction'], ascending=False, kind='stable').reset_index(drop=True)


def _freeze_types(df, kwargs):
    """Determine data types, and the score and test that depend on it, on all rows instead of in every subset."""
    df = df.copy()
    df.columns = df.columns.astype(str)
    types = infer_data_type(df)
    # Integers with few distinct values are discrete, and a subset of the rows can have fewer distinct values.
    df = df.astype({col: float for col in types['continuous']})
    kwargs = dict(kwargs)
    if kwargs.get('scoretype', 'auto') == 'auto':
        kwargs['scoretype'] = default_scoretype(types['dtype'])
    params_pc = dict(kwargs.get('params_pc', {}))
    params_pc['ci_test'] = default_ci_test(types['dtype'], params_pc.get('ci_test', 'auto'))
    kwargs['params_pc'] = params_pc
    return df, kwargs


def _directions(model, cpdag, kwargs):
    """Adjacency matrix with 1 for a directed edge, and 0.5 in both directions for an edge without direction."""
    adjmat = (model['adjmat'].abs() > 0).astype(float)
    if not cpdag or 'lingam' in model['config']['method']:
        return adjmat

    pdag = model['model'].to_pdag()
    # Some directions are known by the constraints of the user, and others then follow from these.
    forbidden, required = set(), set(map(tuple, kwargs.get('fixed_edges') or []))
    if kwargs.get('bw_list_method') == 'edges':
        forbidden = set(map(tuple, kwargs.get('black_list') or []))
        if kwargs.get('white_list'):
            forbidden |= set(itertools.permutations(adjmat.columns, 2)) - set(map(tuple, kwargs['white_list']))
    if kwargs.get('prior') == 'cs':
        # A prior that prefers one direction is also information about the direction.
        weights = bn.structure_learning._prior_weights(adjmat.columns, 'cs', kwargs.get('prior_beta'))
        required |= {(i, j) for i, j in model['model_edges'] if weights[(i, j)] != weights[(j, i)]}
    if forbidden or required:
        pdag = ExpertKnowledge(forbidden_edges=forbidden, required_edges=required).apply_expert_knowledge(pdag)
        pdag = pdag.apply_meeks_rules(apply_r4=True)
    for i, j in pdag.undirected_edges:
        adjmat.loc[i, j] = adjmat.loc[j, i] = 0.5
    for i, j in pdag.directed_edges:
        adjmat.loc[i, j], adjmat.loc[j, i] = 1.0, 0.0
    return adjmat


# %% Averaged network
def averaged_network(strength, threshold=None):
    """Create one network from the edges that are found in most of the bootstrap samples.

    Description
    -----------
    Edges with a strength above the threshold are included, in the direction that is seen most often.
    An edge that would create a cycle with stronger edges is left out, with a warning. If both directions are
    seen equally often, the direction is chosen such that no new v-structures are created (if possible). Such a
    direction has no meaning by itself: check the direction in the strength table.

    Parameters
    ----------
    strength : pd.DataFrame
        Result of bn.boot_strength().
    threshold : float, (default: None)
        Edges are included if strength > threshold. None estimates the threshold from the distribution of the
        strengths [1], by comparing it to the ideal situation in which every edge has a strength of either 0 or 1.

    Returns
    -------
    dict with keys:
        'model' : pgmpy DAG
        'model_edges' : Edges
        'adjmat' : Adjacency matrix
        'config' : Configurations, including the threshold
        'strength' : The input table

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('asia', as_dataframe=True)
    >>> strength = bn.boot_strength(df, n_boot=100, seed=42)
    >>> model = bn.averaged_network(strength)
    >>> print(model['config']['threshold'])
    >>> # The network can be used as any other network
    >>> model = bn.parameter_learning.fit(model, df)

    References
    ----------
        * [1] Scutari and Nagarajan, Identifying significant edges in graphical models of molecular networks, Artificial Intelligence in Medicine, 2013

    """
    nodes = list(pd.unique(strength['source']))
    if threshold is None:
        # The strength is the same in both directions; use every pair once.
        once = [nodes.index(i) < nodes.index(j) for i, j in zip(strength['source'], strength['target'])]
        threshold = _strength_threshold(strength['strength'].to_numpy()[once])
        logger.info('Estimated strength threshold: %.3g' % (threshold))

    keep = strength.loc[strength['strength'] > threshold]
    direction = {(i, j): d for i, j, d in zip(keep['source'], keep['target'], keep['direction'])}
    frequency = (keep['strength'] * keep['direction']).sort_values(ascending=False, kind='stable')

    # Edges with a direction, the most frequent ones first.
    directed, undirected = nx.DiGraph(), []
    directed.add_nodes_from(nodes)
    for idx in frequency.index:
        i, j = keep.at[idx, 'source'], keep.at[idx, 'target']
        if np.isclose(direction[(i, j)], direction[(j, i)]):
            if (j, i) not in undirected: undirected.append((i, j))
        elif direction[(i, j)] > direction[(j, i)]:
            if nx.has_path(directed, j, i):
                logger.warning('Edge %s -> %s is left out of the averaged network because it creates a cycle.' % (i, j))
            else:
                directed.add_edge(i, j)

    # Choose a direction for the other edges.
    dag = DAG()
    dag.add_nodes_from(nodes)
    if undirected:
        pdag = PDAG(directed_ebunch=list(directed.edges()), undirected_ebunch=undirected)
        extension = pdag.to_dag()
        for i, j in undirected:
            if extension.has_edge(j, i): i, j = j, i
            directed.add_edge(*((j, i) if nx.has_path(directed, j, i) else (i, j)))
    dag.add_edges_from(directed.edges())

    return {'model': dag,
            'model_edges': list(dag.edges()),
            'adjmat': bn.dag2adjmat(dag),
            'config': {'method': 'averaged', 'threshold': threshold},
            'strength': strength}


def _strength_threshold(p):
    """Threshold that minimizes the L1 distance between the distribution of the strengths and the ideal distribution.

    The ideal distribution has only strengths of 0 and 1 and is therefore constant (t) on [0, 1). The distance to the
    empirical distribution F is the integral of |F(x) - t|, which is minimal for the median of F(x) over x in [0, 1].
    """
    p = np.sort(p)
    x = np.unique(np.r_[0.0, p, 1.0])
    F = np.searchsorted(p, x[:-1], side='right') / len(p)  # F is constant between two strengths
    t = F[np.searchsorted(np.cumsum(np.diff(x)), 0.5 - 1e-12)]
    if t == 0: return 0.0
    return float(p[int(np.ceil(t * len(p) - 1e-9)) - 1])


# %% Strength given the other parents
def arc_strength(model, df, test='auto', alpha=0.05, group=None):
    """Compute the strength of every edge, given the other parents of the target.

    Description
    -----------
    bn.independence_test() tests the source and target of an edge without looking at other variables. Here the other
    parents of the target are taken into account, and the strength is therefore what the edge adds to the model.

    Parameters
    ----------
    model : dict
        The (learned) model, or a model from bn.make_DAG().
    df : pd.DataFrame
        The dataset to compute the strength on.
    test : str, (default: 'auto')
        Conditional independence test, or a structure score.
            * 'auto' : 'chi_square' (discrete), 'pearsonr' (continuous) or 'mixed'
            * 'chi_square', 'g_sq', 'log_likelihood', 'freeman_tuckey', 'modified_log_likelihood', 'neyman', 'cressie_read' (discrete)
            * 'pearsonr' (continuous)
            * 'mixed' (discrete and continuous)
            * Any scoretype of bn.structure_learning.fit(), such as 'bic', 'bic-g' or 'bic-cg'.
    alpha : float, (default: 0.05)
        Significance level for the column stat_test. Not used for structure scores.
    group : str, (default: None)
        Column with the data set of every row, for test='bhd'. Default: the group that is used for structure learning.

    Returns
    -------
    dict
        Copy of the model with the table model['arc_strength'].
            * For a test: source, target, stat_test, p_value, <test>, dof. The table is also stored in
              model['independence_test'], and is therefore used by bn.plot().
            * For a score: source, target, <score>. This is the score of the network minus the score without the edge.
              The edge improves the network if the value is positive.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('asia', as_dataframe=True)
    >>> model = bn.structure_learning.fit(df)
    >>>
    >>> # Test every edge given the other parents
    >>> model = bn.arc_strength(model, df)
    >>> print(model['arc_strength'])
    >>> bn.plot(model)
    >>>
    >>> # Loss in BIC when the edge is removed
    >>> model = bn.arc_strength(model, df, test='bic')

    """
    nodes = list(model['adjmat'].columns)
    missing = [n for n in nodes if n not in df.columns]
    if missing: raise ValueError('[bnlearn] >Variables of the model are missing in the dataframe: %s' % (missing))
    # The score bhd needs the column with the data sets, which is not a variable in the network
    group = group or model.get('config', {}).get('group')
    params = {'group': df[group]} if test == 'bhd' and group is not None else {}
    df = df[nodes]
    edges = [(i, j) for i, j in model['model_edges']]
    parents = {j: [i for i, k in edges if k == j] for _, j in edges}
    test = default_ci_test(infer_data_type(df)['dtype'], test)

    rows = []
    if test in _CI_TESTS:
        for i, j in edges:
            stat, p_value, dof = run_test(test, i, j, [p for p in parents[j] if p != i], df)
            rows.append({'source': i, 'target': j, 'stat_test': p_value <= alpha, 'p_value': p_value, test: stat, 'dof': dof})
        table = normalize_independence_frame(pd.DataFrame(rows), test_name=test)
    else:
        score = bn.structure_learning.SetScoringType(df, test, **params)[0]
        for i, j in edges:
            gain = score.local_score(j, tuple(parents[j])) - score.local_score(j, tuple(p for p in parents[j] if p != i))
            rows.append({'source': i, 'target': j, test: gain})
        table = pd.DataFrame(rows, columns=['source', 'target', test])

    out = copy.deepcopy(model)
    out['arc_strength'] = table
    if test in _CI_TESTS: out['independence_test'] = table
    return out
