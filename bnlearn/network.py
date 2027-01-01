"""Functionalities for network creation, clustering and plotting."""
# ------------------------------------
# Name        : network.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------


# %% Libraries
import logging
logger = logging.getLogger("bnlearn")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_hex

import pandas as pd
import numpy as np
import community
import networkx as nx
from sklearn.preprocessing import MinMaxScaler
from ismember import ismember
from pgmpy.base import DAG
import bnlearn as bn

# %% Make graph from adjacency matrix
def to_graph(adjmat):
    assert float(nx.__version__)>2, 'This function requires networkx to be v2 or higher. Try to: pip install --upgrade networkx'
    adjmat = is_DataFrame(adjmat)
    logger.info('Making graph')
    G=nx.from_pandas_adjacency(adjmat)
    return(G)


# %% Convert Adjmat to graph (G) (also works with lower versions of networkx)
def adjmat2graph(adjmat):
    G = nx.DiGraph()  # Directed graph
    # Add all nodes first, so that nodes without any incoming or outgoing
    # edges (isolated nodes) are still part of the graph.
    G.add_nodes_from(adjmat.columns.values)
    # Convert adjmat to source target
    df_edges=adjmat.stack().reset_index()
    df_edges.columns=['source', 'target', 'weight']
    df_edges['weight']=df_edges['weight'].astype(float)

    # Add directed edge with weigth
    for i in range(df_edges.shape[0]):
        if df_edges['weight'].iloc[i]!=0:
            # Setup color
            if df_edges['weight'].iloc[i]==1:
                color='k'
            elif df_edges['weight'].iloc[i]>1:
                color='r'
            elif df_edges['weight'].iloc[i]<0:
                color='b'
            else:
                color='p'

            # Create edge in graph
            G.add_edge(df_edges['source'].iloc[i], df_edges['target'].iloc[i], weight=np.abs(df_edges['weight'].iloc[i]), color=color)
    # Return
    return(G)

# %% Compute similarity matrix
def compute_centrality(G, centrality='betweenness'):
    logger.info('Computing centrality %s' %(centrality))
    if centrality=='betweenness':
        bb=nx.centrality.betweenness_centrality(G)
    elif centrality=='closeness':
        bb=nx.centrality.closeness_centrality(G)
    elif centrality=='eigenvector':
        bb=nx.centrality.eigenvector_centrality(G)
    elif centrality=='degree':
        bb=nx.centrality.degree_centrality(G)
    elif centrality=='edge':
        bb=nx.centrality.edge_betweenness(G)
    elif centrality=='harmonic':
        bb=nx.centrality.harmonic_centrality(G)
    elif centrality=='katz':
        bb=nx.centrality.katz_centrality(G)
    elif centrality=='local':
        bb=nx.centrality.local_reaching_centrality(G)
    elif centrality=='out_degree':
        bb=nx.centrality.out_degree_centrality(G)
    elif centrality=='percolation':
        bb=nx.centrality.percolation_centrality(G)
    elif centrality=='second_order':
        bb=nx.centrality.second_order_centrality(G)
    elif centrality=='subgraph':
        bb=nx.centrality.subgraph_centrality(G)
    elif centrality=='subgraph_exp':
        bb=nx.centrality.subgraph_centrality_exp(G)
    elif centrality=='information':
        bb=nx.centrality.information_centrality(G)
    else:
        logger.error('Error: Centrality <%s> does not exist!' %(centrality))
    # Set the attributes
    score=np.array([*bb.values()])
    nx.set_node_attributes(G, bb, centrality)

    return(G, score)

# %% compute clusters
def cluster(G):
    logger.info('Clustering using best partition')
    # Partition
    partition=community.best_partition(G)
    # Set property to node
    nx.set_node_attributes(G, partition, 'clusterlabel')
    # Extract labels
    labx=[partition.get(node) for node in G.nodes()]
    labx=np.array(labx)

    return(G, labx)

# %% Normalize in good d3 range
def normalize_size(getsizes, minscale=0.1, maxscale=4):
    getsizes = MinMaxScaler(feature_range=(minscale, maxscale)).fit_transform(getsizes).flatten()
    return(getsizes)

# %% Convert dataframe to Graph
def df2G(df_nodes, df_edges):
    # Put edge information in G
    #    G = nx.from_pandas_edgelist(df_edges, 'source', 'target', ['weight', 'edge_weight','edge_width','source_label','target_label'])

    colnames=list(df_edges.columns.values[~np.isin(df_edges.columns.values, ['source', 'target'])])
    G = nx.from_pandas_edgelist(df_edges, 'source', 'target', colnames)

    # Put node info in G
    getnodes=[*G.nodes]
    for col in df_nodes.columns:
        for i in range(0, df_nodes.shape[0]):
            if np.any(np.isin(getnodes, df_nodes.index.values[i])):
                G.nodes[df_nodes.index.values[i]][col] = str(df_nodes[col].iloc[i])

    return(G)

# %% Convert Graph to dataframe
def G2df(G, node_color=None, node_label=None, node_size=100, edge_distance_minmax=[1, 100]):
    # Nodes
    df_node_names=pd.DataFrame([*G.nodes], columns=['node_name'])
    df_node_props=pd.DataFrame([*G.nodes.values()])
    df_nodes=pd.concat([df_node_names, df_node_props], axis=1)

    if not np.any(df_nodes.columns=='node_color'):
        df_nodes['node_color']='#000080'
    if not np.any(df_nodes.columns=='node_color_edge'):
        df_nodes['node_color_edge']='#000000'
    if not np.any(df_nodes.columns=='node_size_edge'):
        df_nodes['node_size_edge']=1
    if not isinstance(node_label, type(None)):
        df_nodes['node_label']=node_label

    if np.any(df_nodes.columns=='node_size'):
        df_nodes['node_size']=normalize_size(df_nodes['node_size'].values.reshape(-1, 1), 1, 10)
    else:
        df_nodes['node_size']=10

    # Edges
    df_edge_links=pd.DataFrame([*G.edges], columns=['source_label', 'target_label'])
    df_edge_props=pd.DataFrame([*G.edges.values()])
    df_edges=pd.concat([df_edge_links, df_edge_props], axis=1)

    # Source and target values
    df_nodes['index_value']=None
    df_edges['source']=None
    df_edges['target']=None
#    uinodes=np.unique(np.append(df_edges['source_label'], df_edges['target_label']))
    uinodes=np.unique(df_nodes['node_name'])
    for i in range(0, len(uinodes)):
        I=(uinodes[i]==df_edges['source_label'])
        df_edges['source'].loc[I]=i
        I=(uinodes[i]==df_edges['target_label'])
        df_edges['target'].loc[I]=i

        I=df_nodes['node_name']==uinodes[i]
        df_nodes['index_value'].loc[I]=i

    df_nodes.set_index(df_nodes['index_value'], inplace=True)
    del df_nodes['index_value']

    # Include width and weights
    if not np.any(df_edges.columns=='edge_weight') and np.any(df_edges.columns=='weight'):
        df_edges['edge_weight']=normalize_size(df_edges['weight'].values.reshape(-1, 1), edge_distance_minmax[0], edge_distance_minmax[1])
    else:
        df_edges['edge_weight']=2
    if not np.any(df_edges.columns=='edge_width'):
        df_edges['edge_width']=2
    if not np.any(df_edges.columns=='weight'):
        df_edges['weight']=2

    # Remove self-loops
    I=df_edges['source']!=df_edges['target']
    df_edges=df_edges.loc[I, :].reset_index(drop=True)

    return(df_nodes, df_edges)


# %% Comparison of two networks
# Missing edges: thicker line with a long dash pattern (offset, (dash, gap)); the pattern scales with the line width.
# The default 'dashed' pattern at the default edge width looks almost solid on diagonal lines.
_DASHED = (0, (3, 2.5))
_DASHED_WIDTH = 2

# Style per edge status: (color, dashed). Used by the static plot and the mermaid output.
_EDGE_STATUS_STYLE = {'correct': ('k', False), 'extra': ('r', False), 'missing': ('k', True), 'reversed': ('g', False)}
_EDGE_STATUS_LEGEND = {'correct': 'Correct edge', 'extra': 'Extra edge (false positive)',
                       'missing': 'Missing edge (false negative)', 'reversed': 'Reversed edge'}


def _status_style(edge_colors=None):
    """Style per edge status, optionally with user colors: {'correct': 'tab:green', 'extra': 'tab:red', ...}."""
    style = dict(_EDGE_STATUS_STYLE)
    for status, color in (edge_colors or {}).items():
        if status not in style:
            raise ValueError('Unknown edge status %s. Choose from %s.' % (status, list(style.keys())))
        style[status] = (color, style[status][1])
    return style


def _diff_adjmat(adjmat_true, adjmat_pred):
    """Match two adjacency matrices and compute the difference.

    Returns the boolean true and predicted adjacency matrices and adjmat_diff:
    1: correct edge, 2: extra edge (false positive), -1: missing edge (false negative).
    """
    # Make sure columns and indices to match
    [IArow, IBrow]=ismember(adjmat_true.index.values, adjmat_pred.index.values)
    [IAcol, IBcol]=ismember(adjmat_true.columns.values, adjmat_pred.columns.values)
    adjmat_true = adjmat_true.loc[IArow, IAcol]
    adjmat_pred = adjmat_pred.iloc[IBrow, IBcol]

    # Make sure it is boolean adjmat. The coefficients of continuous networks can be negative.
    adjmat_true = (adjmat_true>0) | (adjmat_true<0)
    adjmat_pred = (adjmat_pred>0) | (adjmat_pred<0)

    # Check whether order is correct
    assert np.all(adjmat_true.columns.values==adjmat_pred.columns.values), 'Column order of both input values could not be matched'
    assert np.all(adjmat_true.index.values==adjmat_pred.index.values), 'Row order of both input values could not be matched'

    # Setup graph
    adjmat_diff = adjmat_true.astype(int)
    adjmat_diff[(adjmat_true.astype(int) - adjmat_pred.astype(int))<0]=2
    adjmat_diff[(adjmat_true.astype(int) - adjmat_pred.astype(int))>0]=-1
    return adjmat_true, adjmat_pred, adjmat_diff


def _edge_status(adjmat_diff):
    """Status of each edge: 'correct', 'extra' (FP), 'missing' (FN) or 'reversed'.

    Reversed: a FP and a FN between the same two nodes. This is ONE edge that points in the predicted (wrong)
    direction; the FN edge in the true direction is removed. Returns {(source, target): status}.
    """
    names = {1: 'correct', 2: 'extra', -1: 'missing'}
    status = {}
    for (u, v), value in adjmat_diff.stack().items():
        if value != 0:
            status[(u, v)] = names[int(value)]
    for (u, v) in list(status.keys()):
        if u != v and status.get((u, v)) == 'extra' and status.get((v, u)) == 'missing':
            status[(u, v)] = 'reversed'
            del status[(v, u)]
    return status


# %% Equivalence class and distance between networks
def _structure(model):
    """Boolean adjacency matrix of a model (dict) or adjacency matrix."""
    adjmat = model.get('adjmat') if isinstance(model, dict) else model
    if not isinstance(adjmat, pd.DataFrame) or set(adjmat.index) != set(adjmat.columns):
        raise ValueError('[bnlearn] >Input must be a model with the key "adjmat", or an adjacency matrix with the same rows and columns.')
    return adjmat.loc[adjmat.columns].astype(float) != 0


def cpdag(model):
    """Equivalence class of a network: which directions can be learned from observational data?

    Description
    -----------
    Different networks can describe exactly the same (in)dependencies. A->B->C, A<-B<-C and A<-B->C are an example. Such
    networks are equivalent, and observational data can not tell which one is correct. All networks in the equivalence class
    have the same connections, and the edges that point in the same direction in every one of them are directed in the
    CPDAG (completed partially directed acyclic graph). The other edges are undirected.

    Parameters
    ----------
    model : dict or pd.DataFrame
        Model with the key 'adjmat', or an adjacency matrix. The network must be a DAG.

    Returns
    -------
    dict with keys:
        'adjmat' : Adjacency matrix. An undirected edge is True in both directions.
        'directed_edges' : List of edges (source, target) with a direction that is the same in all equivalent networks.
        'undirected_edges' : List of edges with a direction that can not be determined.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>> out = bn.cpdag(model)
    >>> out['directed_edges']
    [('Sprinkler', 'Wet_Grass'), ('Rain', 'Wet_Grass')]
    >>> out['undirected_edges']
    [('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain')]

    References
    ----------
    * Chickering, Learning Equivalence Classes of Bayesian-Network Structures, Journal of Machine Learning Research, 2002

    """
    adjmat = _structure(model)
    edges = [(i, j) for i in adjmat.index for j in adjmat.columns if adjmat.loc[i, j]]
    dag = DAG()
    dag.add_nodes_from(adjmat.columns)
    dag.add_edges_from(edges)
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError('[bnlearn] >The network must be a DAG: it contains a cycle or undirected edges.')

    directed = dag.to_pdag().directed_edges
    undirected = [edge for edge in edges if edge not in directed]
    for i, j in undirected: adjmat.loc[j, i] = True
    return {'adjmat': adjmat, 'directed_edges': [edge for edge in edges if edge in directed], 'undirected_edges': undirected}


def shd(model1, model2, cpdag=True):
    """Structural Hamming distance: the number of connections that differ between two networks.

    Description
    -----------
    Each pair of variables counts for one if the edge between them is missing in one of the networks, or has another direction.
    The distance is 0 for the same network, and does not depend on the order of the two models.

    Parameters
    ----------
    model1, model2 : dict or pd.DataFrame
        Models with the key 'adjmat', or adjacency matrices. Both must have the same variables.
    cpdag : bool, (default: True)
        True: Compare the equivalence classes, see bn.cpdag(). A different direction only counts if observational data
        can tell the difference.
        False: Compare the edges as they are, and count every different direction. Use this for methods that
        determine all directions, such as LiNGAM.

    Returns
    -------
    int
        Number of differences.

    Examples
    --------
    >>> import bnlearn as bn
    >>> true_model = bn.make_DAG([('A', 'B'), ('B', 'C')])
    >>> model = bn.make_DAG([('B', 'A'), ('B', 'C')])
    >>>
    >>> bn.shd(true_model, model)
    0
    >>> bn.shd(true_model, model, cpdag=False)
    1

    References
    ----------
    * Tsamardinos et al, The max-min hill-climbing Bayesian network structure learning algorithm, Machine Learning, 2006

    """
    adjmat1, adjmat2 = _structure(model1), _structure(model2)
    different = sorted(map(str, set(adjmat1.columns) ^ set(adjmat2.columns)))
    if different:
        raise ValueError('[bnlearn] >Both networks must have the same variables. Only in one of them: %s' % (different))
    if cpdag:
        adjmat1, adjmat2 = _to_cpdag(adjmat1), _to_cpdag(adjmat2)
    changed = (adjmat1 != adjmat2.loc[adjmat1.index, adjmat1.columns]).to_numpy()
    return int(np.triu(changed | changed.T).sum())


def sid(true_model, model):
    """Structural intervention distance: how often does a network give a wrong answer about the effect of an intervention?

    Description
    -----------
    For every ordered pair of variables (X, Y), the effect of an intervention on X on the distribution of Y can be computed from
    observational data by adjusting for the parents of X. The distance is the number of pairs for which the
    parents in the learned network result in the wrong effect, if the true network is correct.

    An extra edge often does no harm, while an edge in the wrong direction can give wrong effects for many pairs. Networks with
    the same structural Hamming distance can therefore have a very different SID. Use bn.shd() to count the
    differences between the edges.

    Parameters
    ----------
    true_model : dict or pd.DataFrame
        The true network. Model with the key 'adjmat', or an adjacency matrix. Must be a DAG.
    model : dict or pd.DataFrame
        The network to evaluate, with the same variables. Must be a DAG.

    Returns
    -------
    int
        Number of ordered pairs with a wrong effect, from 0 (best) to p * (p - 1) for p variables.
        The order of the two networks matters: bn.sid(a, b) and bn.sid(b, a) are different.

    Examples
    --------
    >>> import bnlearn as bn
    >>> true_model = bn.make_DAG([('A', 'B'), ('B', 'C')])
    >>> model = bn.make_DAG([('B', 'A'), ('B', 'C')])
    >>> bn.sid(true_model, model)
    3

    References
    ----------
    * Peters and Buhlmann, Structural Intervention Distance for Evaluating Causal Graphs, Neural Computation, 2015

    """
    adjmat_true, adjmat = _structure(true_model), _structure(model)
    different = sorted(map(str, set(adjmat_true.columns) ^ set(adjmat.columns)))
    if different:
        raise ValueError('[bnlearn] >Both networks must have the same variables. Only in one of them: %s' % (different))
    true, learned = nx.from_pandas_adjacency(adjmat_true, create_using=nx.DiGraph), nx.from_pandas_adjacency(adjmat, create_using=nx.DiGraph)
    if not (nx.is_directed_acyclic_graph(true) and nx.is_directed_acyclic_graph(learned)):
        raise ValueError('[bnlearn] >Both networks must be a DAG: one contains a cycle or undirected edges.')
    descendants = {node: nx.descendants(true, node) for node in true}

    distance = 0
    for x in true:
        parents = set(learned.predecessors(x))
        if parents == set(true.predecessors(x)): continue
        for y in true:
            if y == x: continue
            if y in parents:
                # The learned network states that x has no effect on y
                distance += y in descendants[x]
            else:
                distance += not _valid_adjustment(true, descendants, x, y, parents)
    return int(distance)


def edge_metrics(true_model, model):
    """Precision and recall of the edges in a network, compared to the true network.

    Description
    -----------
    The connections and their directions are evaluated separately, because a method can find the correct connections with the wrong
    directions. A connection is counted once, whatever its direction.

    Parameters
    ----------
    true_model : dict or pd.DataFrame
        The true network. Model with the key 'adjmat', or an adjacency matrix.
    model : dict or pd.DataFrame
        The network to evaluate, with the same variables.

    Returns
    -------
    dict with keys:
        'edges' : Number of connections in the evaluated network.
        'precision' : Fraction of the connections that are in the true network.
        'recall' : Fraction of the true connections that are found.
        'f1' : Harmonic mean of the precision and recall.
        'direction_recall' : Fraction of the true connections that are found with the correct direction.
        A fraction is 0 if there are no connections to divide by.

    Examples
    --------
    >>> import bnlearn as bn
    >>> true_model = bn.make_DAG([('A', 'B'), ('B', 'C')])
    >>> model = bn.make_DAG([('B', 'A'), ('B', 'C'), ('A', 'C')])
    >>> bn.edge_metrics(true_model, model)
    {'edges': 3, 'precision': 0.6666666666666666, 'recall': 1.0, 'f1': 0.8, 'direction_recall': 0.5}

    """
    adjmat_true, adjmat = _structure(true_model), _structure(model)
    different = sorted(map(str, set(adjmat_true.columns) ^ set(adjmat.columns)))
    if different:
        raise ValueError('[bnlearn] >Both networks must have the same variables. Only in one of them: %s' % (different))
    true, found = adjmat_true.to_numpy(), adjmat.loc[adjmat_true.index, adjmat_true.columns].to_numpy()
    same = (true == found) & (true.T == found.T)
    true, found = np.triu(true | true.T, k=1), np.triu(found | found.T, k=1)
    n_true, n_found, correct = int(true.sum()), int(found.sum()), int((true & found).sum())
    return {'edges': n_found,
            'precision': correct / n_found if n_found else 0.0,
            'recall': correct / n_true if n_true else 0.0,
            'f1': 2 * correct / (n_true + n_found) if n_true + n_found else 0.0,
            'direction_recall': int((true & same).sum()) / n_true if n_true else 0.0}


def _valid_adjustment(dag, descendants, x, y, adjustment):
    """Does adjusting for these variables give the effect of x on y in this network?"""
    causal = {node for node in descendants[x] if node == y or y in descendants[node]}
    # A variable on a path from x to y, or that is changed by such a variable
    if any(z in causal or z in descendants[node] for z in adjustment for node in causal): return False
    # All other paths between x and y must be blocked
    other_paths = dag.copy()
    other_paths.remove_edges_from([(x, node) for node in causal])
    return nx.is_d_separator(other_paths, x, y, adjustment)


def _to_cpdag(adjmat):
    """An adjacency matrix with undirected edges, such as the output of cpdag(), is used as it is."""
    return adjmat if (adjmat & adjmat.T).any(axis=None) else cpdag(adjmat)['adjmat']


# %% Compare networks
def compare(model1, model2, pos=None, showfig=True, width=None, height=None, layout='graphviz_layout_custom',
            scale=1, title='Network comparison', node_color=None, node_size=None, side_by_side=False, params_static=None,
            output='static', params_interactive=None, params_mermaid=None, title1='DAG by model 1', title2='DAG by model 2',
            edge_label='auto', confusion_matrix=True, edge_colors=None):
    """Compare two networks and plot the differences.

    The figure uses the same static plot logic as bn.plot (shared layout, node/edge styling,
    figure parameters). Edges: black = correct edge, red = extra edge (false positive),
    black dashed = missing edge (false negative), green = reversed edge (the edge exists in both
    networks but in opposite directions, i.e., a false positive and a false negative between the same
    two nodes). The arrow of a reversed edge points in the predicted (wrong) direction.

    Parameters
    ----------
    adjmat_true : pd.DataFrame
        Adjacency matrix of the network 1.
    adjmat_pred : pd.DataFrame
        Adjacency matrix of the network 2.
    pos : dict, optional
        Existing node coordinates, e.g., ``bn.plot(truth)['pos']``. The default is None, in which case
        the layout is computed from the first input network (adjmat_true) with the same logic as plot(),
        so the nodes are positioned as in ``bn.plot(truth)`` and the second network is mapped on top of it.
    side_by_side : bool, optional
            If True (and output='static'), plot the network 1 (left pane) and the network 2
            (right pane) side-by-side, sharing the same node layout. The difference overlay plot is
            skipped in this mode. Default is False.
    showfig : bool
        Show the confusion matrix and the network plot.
    width, height : float, optional
        Figure size. Overrules params_static['figsize'].
    layout : str
        Layout of the network. Default 'graphviz_layout_custom' (hierarchical top-down), as in plot().
    scale : float
        Scale of the layout.
    title : str
        Title of the network plot.
    node_color, node_size : optional
        Overrule the default node color and size.
    params_static : dict, optional
        Static plot parameters, identical to those of plot() (font_size, alpha, arrowstyle, dpi, ...).
    output : str
        'static': Static matplotlib plot (default).
        'interactive': Interactive web-based graph (d3blocks flowgraph). Edge status is shown by color,
        dashed line and edge label (extra / missing / reversed); the layout is made by d3blocks.
        'mermaid': Mermaid code (flowchart), printed and optionally saved. Use compare_mermaid() to get the code as a string.
        The confusion matrix is shown for every output type (when showfig=True).
    params_interactive : dict, optional
        Settings for output='interactive', same keys as in plot() ('direction', 'layout', 'filepath', 'notebook',
        'dark_mode', 'figsize', 'animate', 'show_side_panel', 'show_top_panel', 'bgcolor').
    params_mermaid : dict, optional
        Settings for output='mermaid': {'direction': 'TB', 'legend': True, 'filepath': None, 'show': True}.
    edge_colors : dict, optional
        Overrule the color per edge status (static and interactive output), for example
        {'correct': '#2a7f3f', 'extra': '#c0392b', 'reversed': '#c0392b'}. Keys: 'correct', 'extra', 'missing', 'reversed'.
        Missing edges stay dashed. The default is None (black, red, black dashed, green).

    Returns
    -------
    scores : dict
        Confusion matrix scores.
    adjmat_diff : pd.DataFrame
        1: correct edge, 2: extra edge (false positive), -1: missing edge (false negative).
    """
    adjmat_true, adjmat_pred = model1['adjmat'], model2['adjmat']
    # Match the two adjacency matrices and compute the difference
    adjmat_true, adjmat_pred, adjmat_diff = _diff_adjmat(adjmat_true, adjmat_pred)

    # Get edges
    y_true = adjmat_true.stack().reset_index()[0].values
    y_pred = adjmat_pred.stack().reset_index()[0].values

    # Confusion matrix
    scores = bn.confmatrix.twoclass(
        y_true,
        y_pred,
        threshold=0.5,
        classnames=['Disconnected', 'Connected'],
        title='',
        cmap=plt.cm.Blues,
        showfig=confusion_matrix,
        xlabel=title2,
        ylabel=title1,
    )

    if showfig:
        if output == 'static' and side_by_side:
            # _plot_side_by_side(adjmat_true, adjmat_pred, pos=pos, scale=scale, layout=layout, title=title, width=width, height=height, node_color=node_color, node_size=node_size, params_static=params_static, title1=title1, title2=title2)
            _plot_side_by_side(model1, model2, adjmat_true, adjmat_pred, pos=pos, scale=scale, layout=layout,
                       title=title, width=width, height=height, node_color=node_color, node_size=node_size,
                       params_static=params_static, title1=title1, title2=title2, edge_label=edge_label)
            
            # fig, axes = plt.subplots(1, 2, figsize=(14, 7))
            # # Make plot 1
            # G = bn.plot(model1, edge_label=edge_label, output='static', params_static=params_static, title=title1, ax=axes[0])
            # # Make plot 2
            # bn.plot(model2, edge_label=edge_label, output='static', params_static=params_static, pos=G['pos'], title=title2, ax=axes[1])
            # # Setup figure
            # plt.tight_layout()
            # plt.show()

        elif output == 'static' and not side_by_side:
            _plot_compare(adjmat_true, adjmat_diff, pos=pos, scale=scale, layout=layout, title=title, width=width, height=height, node_color=node_color, node_size=node_size, params_static=params_static, edge_colors=edge_colors)
        elif output == 'interactive':
            _plot_compare_interactive(adjmat_diff, title=title, node_color=node_color, node_size=node_size, params_interactive=params_interactive, params_static=params_static, edge_colors=edge_colors)
        else:
            from .mermaid import compare_mermaid_code, write_mermaid
            params_mermaid = {**{'direction': 'TB', 'legend': True, 'filepath': None, 'show': True}, **(params_mermaid or {})}
            code = compare_mermaid_code(adjmat_diff, direction=params_mermaid['direction'], title=title, legend=params_mermaid['legend'], node_color=node_color or '#ADD8E6')
            write_mermaid(code, params_mermaid['filepath'])
            if params_mermaid['show']:
                logger.debug(code)

    # Return
    return scores, adjmat_diff


# %% Side-by-side static plot: network 1 (left) and network 2 (right)
def _plot_side_by_side(model1,
                       model2,
                       adjmat_true,
                       adjmat_pred,
                       pos=None,
                       scale=1,
                       layout='graphviz_layout_custom',
                       title='Network comparison',
                       width=None,
                       height=None,
                       node_color=None,
                       node_size=None,
                       params_static=None,
                       title1='DAG by model 1',
                       title2='DAG by model 2',
                       edge_label='auto',
                       ):
    """Plot network 1 (left) and network 2 (right) side-by-side with a shared layout.

    Uses bn.plot for both panels so styling stays consistent with the rest of the library.
    Edges that differ between the two networks (present in only one, or reversed) are colored red.
    Edges shared with the same direction keep the default edge color.
    """
    from .plot import get_edge_properties, resolve_static_params

    params_static = resolve_static_params(params_static, width=width, height=height)
    if layout is not None:
        params_static['layout'] = layout

    # Color edges that are not present (same direction) in the other network red.
    edges_true = set(adjmat2graph(adjmat_true.astype(int)).edges())
    edges_pred = set(adjmat2graph(adjmat_pred.astype(int)).edges())
    ep1 = get_edge_properties(model1, minscale=params_static['minscale'], maxscale=params_static['maxscale'])
    ep2 = get_edge_properties(model2, minscale=params_static['minscale'], maxscale=params_static['maxscale'])
    for e in ep1:
        if e not in edges_pred:
            ep1[e]['color'] = 'r'
    for e in ep2:
        if e not in edges_true:
            ep2[e]['color'] = 'r'
    
    # Create figure
    figsize = params_static['figsize']
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=params_static.get('dpi', 125))
    ps = {**params_static, 'showplot': False}
    
    # Make plot 1
    out1 = bn.plot(model1, edge_label=edge_label, output='static', params_static=ps, edge_properties=ep1, node_color=node_color, node_size=node_size, title=title1, ax=axes[0], pos=pos, scale=scale)
    # Make plot 2
    bn.plot(model2, edge_label=edge_label, output='static', params_static=ps, edge_properties=ep2, node_color=node_color, node_size=node_size, pos=out1['pos'], title=title2, ax=axes[1], scale=scale)
    
    # Finalize figure
    if title: fig.suptitle(title)
    fig.tight_layout()
    if params_static.get('showplot', True):
        plt.show()

    return fig


# %% Shared graph and properties of the comparison (static and interactive plot)
def _compare_properties(adjmat_diff, params_static, node_color=None, node_size=None, edge_colors=None):
    """Graph, node and edge properties of the comparison, created with the same functions as plot()."""
    from .plot import get_node_properties, get_edge_properties, _plot_properties

    # Graph with all nodes (also isolated). Values in adjmat_diff: 1=correct, 2=extra (FP), -1=missing (FN)
    G = adjmat2graph(adjmat_diff)

    # Node size/color and edge thickness are identical to plot()
    model_diff = {'adjmat': adjmat_diff.astype(float)}
    node_properties = get_node_properties(model_diff, node_size=800)
    edge_properties = get_edge_properties(model_diff, minscale=params_static['minscale'], maxscale=params_static['maxscale'])

    # Only color and line/arrow style differ: they indicate the status of the edge.
    # correct: black solid | extra (FP): red solid | missing (FN): black dashed
    # reversed (FP and FN between the same two nodes): ONE green edge with only the arrow of the wrong
    # (predicted) direction. The FN edge in the true direction is not drawn.
    arrow = params_static['arrowstyle']
    status = _edge_status(adjmat_diff)
    style_map = _status_style(edge_colors)
    for edge in list(edge_properties.keys()):
        if edge not in status:
            del edge_properties[edge]
            G.remove_edge(*edge)
            continue
        color, dashed = style_map[status[edge]]
        edge_properties[edge].update({'color': color, 'style': _DASHED if dashed else 'solid', 'arrowstyle': arrow})
        if status[edge] == 'missing':
            edge_properties[edge]['weight'] = _DASHED_WIDTH
    nodelist, node_colors, node_sizes, edgelist, edge_colors, edge_weights, _, _ = _plot_properties(G, node_properties, edge_properties, node_color, node_size)
    return {'G': G, 'status': status, 'edge_properties': edge_properties, 'nodelist': nodelist, 'node_colors': node_colors,
            'node_sizes': node_sizes, 'edgelist': edgelist, 'edge_colors': edge_colors, 'edge_weights': edge_weights}


# %% Plot the difference graph using the static plot logic of bn.plot
def _plot_compare(adjmat_true, adjmat_diff, pos=None, scale=1, layout='graphviz_layout_custom', title='Network comparison',
                  width=None, height=None, node_color=None, node_size=None, params_static=None, edge_colors=None):
    # Lazy import to prevent circular imports (plot imports network).
    from .plot import resolve_static_params, compute_static_layout, _plot_static

    # Same parameter handling as plot()
    params_static = resolve_static_params(params_static, width=width, height=height)
    if layout is not None:
        params_static['layout'] = layout

    props = _compare_properties(adjmat_diff, params_static, node_color=node_color, node_size=node_size, edge_colors=edge_colors)
    style_map = _status_style(edge_colors)
    G, edge_properties, edgelist = props['G'], props['edge_properties'], props['edgelist']
    edge_styles = [edge_properties[e]['style'] for e in edgelist]
    edge_arrowstyles = [edge_properties[e]['arrowstyle'] for e in edgelist]

    # Layout: the node positions are determined by the FIRST input network (the truth), using the same
    # logic as plot(). The differences with the second network are drawn on top of these positions.
    # (The diff graph itself is not used for the layout, as it can contain cycles and extra edges.)
    if pos is None:
        G_truth = adjmat2graph(adjmat_true.astype(int))
        pos = compute_static_layout(G_truth, pos=None, scale=scale, layout=params_static['layout'])
    else:
        pos = dict(pos)
    # Safety net: nodes without coordinates (e.g., a user-provided pos that is incomplete)
    missing = [node for node in G.nodes() if node not in pos]
    if len(missing) > 0:
        logger.warning('No coordinates for nodes %s in <pos>. These are positioned using the layout of the diff graph.' %(missing))
        pos_fill = compute_static_layout(G, pos=None, scale=scale, layout=params_static['layout'])
        pos.update({node: pos_fill[node] for node in missing})

    # Draw using the shared static plotter. Edge colors indicate the status, therefore no numeric labels.
    fig = _plot_static(adjmat_diff, params_static, props['nodelist'], props['node_colors'], props['node_sizes'], G, pos,
                       props['edge_colors'], props['edge_weights'], title=title, visible=params_static['visible'],
                       showplot=False, dpi=params_static['dpi'], edge_label=None, edge_labels={},
                       edge_styles=edge_styles, edge_arrowstyles=edge_arrowstyles)

    # Legend
    handles = [Line2D([0], [0], color=style_map[s][0], lw=2, linestyle=_DASHED if style_map[s][1] else 'solid', label=_EDGE_STATUS_LEGEND[s])
               for s in style_map]
    plt.legend(handles=handles, loc='best', frameon=False)
    if params_static['showplot']:
        plt.show()
    return fig


# %% Interactive plot of the difference graph: same code path as bn.plot(output='interactive')
def _plot_compare_interactive(adjmat_diff, title='Network comparison', node_color=None, node_size=None, params_interactive=None, params_static=None, edge_colors=None):
    """Interactive comparison. The edge status is shown by color, dashed line and label (same colors as the static plot)."""
    from .plot import resolve_static_params, resolve_interactive_params
    from .plot_interactive import plot_interactive

    props = _compare_properties(adjmat_diff, resolve_static_params(params_static), node_color=node_color, node_size=node_size, edge_colors=edge_colors)
    style_map = _status_style(edge_colors)
    labels = {'correct': '', 'extra': 'extra', 'missing': 'missing', 'reversed': 'reversed'}
    edge_style = {edge: {'color': to_hex(style_map[s][0]), 'style': 'dashed' if style_map[s][1] else 'solid', 'label': labels[s]}
                  for edge, s in props['status'].items()}
    params_interactive = resolve_interactive_params(params_interactive)
    return plot_interactive({'adjmat': adjmat_diff}, params_interactive, props['nodelist'], props['node_colors'], props['node_sizes'],
                            props['edgelist'], props['edge_colors'], props['edge_weights'], title, edge_style=edge_style)


# %% Make graph layout
def graphlayout(G, pos, scale=1, layout='graphviz_layout'):
    if pos is None:
        if layout is not None:
            try:
                if layout=='graphviz_layout':
                    from networkx.drawing.nx_pydot import graphviz_layout
                    import copy
                    # Add edges with weights based on independence test results
                    # Set the edges weight to 1. Otherwise the graphviz_layout does not work good.
                    G = copy.deepcopy(G)
                    for edge in G.edges():
                        G.add_edge(*edge, weight=1)
                    # Compute positions
                    pos = graphviz_layout(G, prog="dot")
                else:
                    # Get the layout
                    layout_func = getattr(nx, layout)
                    pos = layout_func(G, scale=scale)
            except:
                logger.warning('Warning: [%s] layout not found. The layout [spring_layout] is used instead.' %(layout))
                pos = nx.spring_layout(G, scale=scale)
        else:
            pos = nx.spring_layout(G, scale=scale)
    else:
        logger.info('Existing coordinates from <pos> are used.')
    return pos


# %% Convert to pandas dataframe
def is_DataFrame(data):
    if isinstance(data, list):
        data=pd.DataFrame(data)
    elif isinstance(data, np.ndarray):
        data=pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        pass
    else:
        logger.info('Typing should be pd.DataFrame()!')
        data=None

    return(data)
