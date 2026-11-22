"""Bayesian techniques for structure learning, parameter learning, inference and sampling."""
# ------------------------------------
# Name        : bnlearn.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See LICENSE
# ------------------------------------

# %% Libraries
import logging
logger = logging.getLogger("bnlearn")
import os
import copy
import itertools
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate
from decimal import Decimal
from itertools import product
from collections import defaultdict

from pgmpy.models import DiscreteBayesianNetwork, NaiveBayes, DiscreteMarkovNetwork
from pgmpy.models import DynamicBayesianNetwork as DBN
from pgmpy.factors.discrete import TabularCPD
from pgmpy.metrics import StructureScore

# from setgraphviz import setgraphviz
import datazets as dz
import pypickle

import bnlearn as bn
try:
    from bnlearn.sampling import sampling as bn_sampling
    from bnlearn.CITests import chi_square, g_sq, log_likelihood, freeman_tuckey, modified_log_likelihood, neyman, cressie_read
    # from bnlearn.plot import plot, get_node_properties, get_edge_properties, hierarchical_layout
    from bnlearn.plot import normalize_independence_frame
    from bnlearn.utils import vec2adjmat, adjmat2vec, adjmat2dict, disable_tqdm, log_prefix
except:
    from sampling import sampling as bn_sampling
    from CITests import chi_square, g_sq, log_likelihood, freeman_tuckey, modified_log_likelihood, neyman, cressie_read
    from plot import normalize_independence_frame
    from utils import vec2adjmat, adjmat2vec, adjmat2dict, disable_tqdm, log_prefix


# %%  Convert adjmat to bayesian model
def to_bayesiannetwork(model):
    """Convert adjacency matrix to BayesianNetwork.

    Convert a adjacency to a Bayesian model. This is required as some of the
    functionalities, such as ``structure_learning`` output a DAGmodel.
    If the output of ``structure_learning`` is provided, the adjmat is extracted and processed.

    Parameters
    ----------
    model : pd.DataFrame()
        Adjacency matrix.

    Raises
    ------
    Exception
        The input should not be None and if a model (as dict) is provided, the key 'adjmat' should be included.

    Returns
    -------
    BayesianNetwork : Object
        BayesianNetwork that can be used in ``parameter_learning.fit``.

    """
    if isinstance(model, dict):
        adjmat = model.get('adjmat', None)
    else:
        adjmat = model
    if adjmat is None: raise Exception('[bnlearn] >Error: input for "bayesiannetwork" should be adjmat or a dict containing a key "adjmat".')

    logger.info('Converting adjmat to BayesianNetwork.')
    # Convert to vector
    vec = adjmat2vec(adjmat)[['source', 'target']].values.tolist()
    # Make BayesianNetwork
    bayesianmodel = DiscreteBayesianNetwork(vec)
    # Add any nodes from the adjmat that have no incoming or outgoing edges
    # (isolated nodes); otherwise they would silently disappear since
    # adjmat2vec() only returns edges.
    bayesianmodel.add_nodes_from(adjmat.columns.values)
    # Return
    return bayesianmodel


# %% Make DAG
def make_DAG(DAG, CPD=None, methodtype='bayes', isolated_nodes=None, checkmodel=True):
    """Create Directed Acyclic Graph based on list.

    Parameters
    ----------
    DAG : list
        list containing source and target in the form of [('A','B'), ('B','C')].
    CPD : list, array-like
        Containing TabularCPD for each node.
    methodtype : str (default: 'bayes')
        * 'bayes': Bayesian model
        * 'nb' or 'naivebayes': Special case of Bayesian Model where the only edges in the model are from the feature variables to the dependent variable. Or in other words, each tuple should start with the same variable name such as: edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
        * 'markov': Markov model
        * 'DBN': DynamicBayesianNetwork
    isolated_nodes : list, optional
        Nodes that should be added to the DAG even though they have no
        incoming or outgoing edges. This is useful, for example, when
        building a ground-truth graph to evaluate causal discovery methods
        (accuracy/precision/recall), where some variables may not be
        connected to anything. The default is None.
    checkmodel : bool
        Check the validity of the model. The default is True

    Returns
    -------
    dict keys:
        * 'adjmat': Adjacency matrix
        * 'model': pgmpy.models
        * 'methodtype': methodtype
        * 'model_edges': Edges

    Examples
    --------
    >>> import bnlearn as bn
    >>> edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    >>> DAG = bn.make_DAG(edges, methodtype='naivebayes')
    >>> fig = bn.plot(DAG)

    Examples
    --------
    >>> import bnlearn as bn
    >>> edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    >>> CPD = bn.build_cpts_from_structure(edges, variable_card=3)
    >>> DAG = bn.make_DAG(edges, CPD=CPD, methodtype='naivebayes')
    >>> fig = bn.plot(DAG)

    Examples
    --------
    >>> import bnlearn as bn
    >>> edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    >>> DAG = bn.make_DAG(edges, methodtype='markov')
    >>> fig = bn.plot(DAG)

    Examples
    --------
    >>> import bnlearn as bn
    >>> edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    >>> DAG = bn.make_DAG(edges, methodtype='DBN')
    >>> fig = bn.plot(DAG)
    >>>
    >>> # Set custom timeslice
    >>> edges = [(('A', 0), ('B', 1)), (('A', 0), ('C', 0)), (('A', 0), ('D', 0))]
    >>> DAG = bn.make_DAG(edges, methodtype='DBN')
    >>> fig = bn.plot(DAG)

    Examples
    --------
    >>> # Add nodes that are not connected to anything (e.g. a ground-truth
    >>> # graph for scoring a causal discovery method)
    >>> import bnlearn as bn
    >>> edges = [('A', 'B'), ('A', 'C')]
    >>> DAG = bn.make_DAG(edges, isolated_nodes=['D', 'E'])
    >>> DAG['adjmat'].columns.tolist()
    >>> # ['A', 'B', 'C', 'D', 'E']

    """
    if methodtype is None:
        logger.warning('Warning: methodtype can not be empty.')
        return None

    # Set names to lower
    if methodtype == 'nb': methodtype = 'naivebayes'
    if methodtype == 'dbn': methodtype = 'DBN'

    if isolated_nodes is not None and not isinstance(isolated_nodes, list):
        isolated_nodes = [isolated_nodes]

    if isinstance(DAG, list):
        # Allow bare node names (not part of a tuple) to be mixed into the edge
        # list; these represent nodes without any incoming or outgoing edges.
        bare_nodes = [node for node in DAG if not isinstance(node, tuple)]
        if len(bare_nodes) > 0:
            DAG = [edge for edge in DAG if isinstance(edge, tuple)]
            isolated_nodes = list(bare_nodes) if isolated_nodes is None else list(isolated_nodes) + list(bare_nodes)

    if isinstance(DAG, list) and CPD is None:
        # Automatically generate placeholder values for the CPTs
        CPD = build_cpts_from_structure(DAG, variable_card=2, methodtype=methodtype, isolated_nodes=isolated_nodes)
    elif isinstance(DAG, dict) and CPD is not None:
        # Extract the DAG from the model
        logger.info('Update current DAG with custom CPD.')
        DAG = list(DAG.get('model_edges'))
    elif isinstance(DAG, dict):
        # Extract the entire model
        DAG = DAG.get('model', None)

    # Make list if required
    if (CPD is not None) and (not isinstance(CPD, list)):
        CPD = [CPD]

    if (not isinstance(DAG, list)) and ('pgmpy' not in str(type(DAG))):
        raise Exception("[bnlearn] >Error: Input DAG should be a list. in the form [('A','B'), ('B','C')] or a <pgmpy.models.BayesianNetwork>")
    elif ('pgmpy' in str(type(DAG))):
        # Extract methodtype from existing model.
        if ('bayesianmodel' in str(type(DAG)).lower()):
            methodtype = 'bayes'
        elif ('naivebayes' in str(type(DAG)).lower()):
            methodtype = 'naivebayes'
        logger.info('No changes made to existing %s DAG.' %(methodtype))
    elif isinstance(DAG, list) and methodtype == 'naivebayes':
        logger.info('%s DAG created.' %(methodtype))
        try:
            edges = DAG
            DAG = NaiveBayes()
            DAG.add_edges_from(edges)
            if isolated_nodes is not None: DAG.add_nodes_from(isolated_nodes)
            # DAG.add_nodes_from(CPD)
            for cpd in CPD: DAG.add_cpds(cpd)
        except ValueError as e:
            logger.error(f"Error: {e}")
            if "Model can only have edges outgoing from:" in str(e):
                logger.error("Invalid structure for NaiveBayes model.")
                logger.error("All nodes must have the same parent (the class variable).")
                logger.error("Use methodtype='bayes' instead if you have a more complex dependency structure.")
                return None
    elif isinstance(DAG, list) and methodtype == 'bayes':
        logger.info('%s DAG created.' %(methodtype))
        edges = DAG
        DAG = DiscreteBayesianNetwork()
        DAG.add_edges_from(edges)
        if isolated_nodes is not None: DAG.add_nodes_from(isolated_nodes)
        # DAG.add_nodes_from(CPD)
        for cpd in CPD: DAG.add_cpds(cpd)
    elif isinstance(DAG, list) and methodtype == 'markov':
        logger.info(f'[{methodtype}] DAG created.')
        logger.info(f'[{methodtype}] is not supported to store the CPTs in the model.')
        edges = DAG
        # DAG = MarkovNetwork(DAG)
        DAG = DiscreteMarkovNetwork()
        DAG.add_edges_from(edges)
        if isolated_nodes is not None: DAG.add_nodes_from(isolated_nodes)
        # DAG.add_nodes_from(CPD)
        # for cpd in CPD: DAG.add_cpds(cpd)
    elif isinstance(DAG, list) and methodtype == 'DBN':
        logger.info('DynamicBayesianNetwork (DBN) DAG created.')
        # Make edges with time slice
        if not has_valid_time_slice(DAG):
            edges = convert_edges_with_time_slice(DAG)
        else:
            edges = DAG

        DAG = DBN()
        DAG.add_edges_from(edges)
        if isolated_nodes is not None:
            raise ValueError('[bnlearn] >isolated_nodes is not yet supported for methodtype="DBN" (a DBN implicitly instantiates every node across both time slices, which requires additional structural changes). Use methodtype="bayes" or add the node(s) directly as self-loops for now.')
        for cpd in CPD: DAG.add_cpds(cpd)

    if CPD is not None:
        for cpd in CPD:
            logger.info(f'[CPD > Update  ] >[Node {cpd.variable}]')
        # Check model
        if checkmodel:
            check_model(DAG)

    # Create adjacency matrix from DAG
    out = {}
    out['adjmat'] = dag2adjmat(DAG)
    out['model'] = DAG
    out['methodtype'] = methodtype
    out['model_edges'] = DAG.edges()
    return out


# %%
def convert_edges_with_time_slice(edges, time_slice=0):
    logger.info('Converting edges to time slice.')
    return [( (u, time_slice), (v, time_slice) ) for u, v in edges]

def has_valid_time_slice(edges):
    """ Example usage.
    edges = [('A', 'B'), ('A', 'C'), ('A', 'D')]
    edgest = [(('A', 0), ('B', 0)), (('A', 0), ('C', 0)), (('A', 0), ('D', 0))]

    # Check edges
    has_valid_time_slice(edges)

    # Check edges
    has_valid_time_slice(edgest)

    """
    for edge in edges:
        u, v = edge
        # Check if both ends of the edge are tuples of the form (node, time_slice)
        if not (isinstance(u, tuple) and isinstance(v, tuple)):
            return False
        if not (isinstance(u[1], int) and isinstance(v[1], int)):
            return False
    return True

# %% Print DAG
def print_CPD(DAG, checkmodel=False):
    """Print DAG-model to screen.

    Parameters
    ----------
    DAG : pgmpy.models.BayesianNetwork
        model of the DAG.
    checkmodel : bool
        Check the validity of the model. The default is True

    Returns
    -------
    dict
        Dictionary containing the CPDs.

    Examples
    --------
    >>> # Import library
    >>> import bnlearn as bn
    >>>
    >>> # Load example dataset
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>>
    >>> # Set edges
    >>> edges = [('Cloudy', 'Sprinkler'),
    >>>          ('Cloudy', 'Rain'),
    >>>          ('Sprinkler', 'Wet_Grass'),
    >>>          ('Rain', 'Wet_Grass')]
    >>>
    >>> # Make the actual Bayesian DAG
    >>> DAG = bn.make_DAG(edges)
    >>> model = bn.parameter_learning.fit(DAG, df)
    >>>
    >>> # Gather and store the CPDs in dictionary contaning dataframes for each node.
    >>> CPD = bn.print_CPD(model)
    >>>
    >>> CPD['Cloudy']
    >>> CPD['Rain']
    >>> CPD['Wet_Grass']
    >>> CPD['Sprinkler']
    >>>
    >>> # Print nicely
    >>> from tabulate import tabulate
    >>> print(tabulate(CPD['Cloudy'], tablefmt="grid", headers="keys"))

    """
    # config = None
    CPDs = {}
    if isinstance(DAG, dict):
        DAG = DAG.get('model', None)

    if ('markovnetwork' in str(type(DAG)).lower()):
        # pgmpy 1.x removed MarkovNetwork.to_bayesian_model(); there is no
        # equivalent conversion left to print CPDs from.
        logger.warning('Warning: printing CPDs of a MarkovNetwork is no longer supported by pgmpy>=1.0. <return>')
        return CPDs

    if 'maximumlikelihood' in str(type(DAG)).lower():
        # print CPDs using Maximum Likelihood Estimators
        for node in DAG.state_names:
            logger.info(DAG.estimate_cpd(node))
    elif ('bayesiannetwork' in str(type(DAG)).lower()) or ('naivebayes' in str(type(DAG)).lower()):
        # print CPDs using Bayesian Parameter Estimation
        if len(DAG.get_cpds())==0:
            logger.warning('No CPDs to print. Hint: Add CPDs as following: <bn.make_DAG(DAG, CPD=[cpd_A, cpd_B, etc])> and use bn.plot(DAG) to make a plot.')
            return CPDs
        for cpd in DAG.get_cpds():
            logger.info("[CPD] >[Node {variable}]:".format(variable=cpd.variable))
            CPDs[cpd.variable] = query2df(cpd)
            print(str(cpd))
        if ('bayesiannetwork' in str(type(DAG)).lower()):
            logger.info('Independencies:\n%s' %(DAG.get_independencies()))
        logger.info('Nodes: %s' %(DAG.nodes()))
        logger.info('Edges: %s' %(DAG.edges()))

    if checkmodel:
        check_model(DAG)

    # Returning dict with CPDs
    return CPDs


# %% Check model CPDs
def check_model(DAG):
    """Check whether the Bayesian network is valid."""

    if DAG is not None:
        from pgmpy.models import LinearGaussianBayesianNetwork

        # Continuous Bayesian Network
        if isinstance(DAG, LinearGaussianBayesianNetwork):
            return DAG.check_model()

        # Discrete Bayesian Network
        if hasattr(DAG, 'get_cpds'):
            for cpd in DAG.get_cpds():
                if not np.all(cpd.values.astype(Decimal).sum(axis=0) == 1):
                    logger.info(f'[CPD > Validate] >[Node {cpd.variable}] >Table Error: Does not sum to 1 but is [{cpd.values.sum(axis=0)}]')
                else:
                    logger.debug(f'[CPD > Validate] >[Node {cpd.variable}] >OK')

    return True

# %% Convert DAG into adjacency matrix
def dag2adjmat(model):
    """Convert model into adjacency matrix.

    Parameters
    ----------
    model : object
        Model object.

    Returns
    -------
    pd.DataFrame
        adjacency matrix.

    Examples
    --------
    >>> import bnlearn as bn
    >>> # Load DAG
    >>> DAG = bn.fetch('sprinkler')
    >>> # Extract edges from model and store in adjacency matrix
    >>> adjmat=bn.dag2adjmat(DAG['model'])

    """
    adjmat = None
    if hasattr(model, 'nodes') and hasattr(model, 'edges'):
        adjmat = pd.DataFrame(data=False, index=model.nodes(), columns=model.nodes()).astype('bool')
        # Fill adjmat with edges
        edges = model.edges()
        # Run over the edges
        for edge in edges:
            adjmat.loc[edge[0], edge[1]]=True
        adjmat.index.name='source'
        adjmat.columns.name='target'
    else:
        logger.error('Could not convert to adjmat because nodes and/or edges were missing.')
    return adjmat


# %%
def sampling(DAG, n=1000, methodtype='bayes', evidence=None):
    return bn_sampling(DAG, n=n, methodtype=methodtype, evidence=evidence)


# %% Convert BIF model to bayesian model
def _bif2bayesian(pathname):
    """Return the fitted bayesian model.

    Example
    -------
    >>> from pgmpy.readwrite import BIFReader
    >>> reader = BIFReader("bif_test.bif")
    >>> reader.get_model()
    <pgmpy.models.BayesianNetwork object at 0x7f20af154320>
    """
    from pgmpy.readwrite import BIFReader
    logger.info('Loading bif file <%s>' %(pathname))
    bifmodel = BIFReader(path=pathname)

    try:
        model = DiscreteBayesianNetwork(bifmodel.variable_edges)
        model.name = bifmodel.network_name
        model.add_nodes_from(bifmodel.variable_names)

        tabular_cpds = []
        for var in sorted(bifmodel.variable_cpds.keys()):
            values = bifmodel.variable_cpds[var]
            cpd = TabularCPD(var, len(bifmodel.variable_states[var]), values,
                             evidence=bifmodel.variable_parents[var],
                             evidence_card=[len(bifmodel.variable_states[evidence_var])
                                            for evidence_var in bifmodel.variable_parents[var]])
            tabular_cpds.append(cpd)

        model.add_cpds(*tabular_cpds)
#        for node, properties in bifmodel.variable_properties.items():
#            for prop in properties:
#                prop_name, prop_value = map(lambda t: t.strip(), prop.split('='))
#                model.node[node][prop_name] = prop_value

        return model

    except AttributeError:
        raise AttributeError('[bnlearn] >First get states of variables, edges, parents and network names')


def query2df(query, variables=None, groupby=None):
    """Convert query from inference model to a dataframe.

    Parameters
    ----------
    query : Object from the inference model.
        Convert query object to a dataframe.
    variables : list
        Order or select variables.
    groupby: list of strings (default: None)
        The query is grouped on the variable name by taking the maximum P value for each catagory.

    Returns
    -------
    df : pd.DataFrame()
        Dataframe with inferences.

    """
    # Continuous CPD path (e.g. pgmpy LinearGaussianCPD)
    if hasattr(query, 'beta') and hasattr(query, 'std') and not hasattr(query, 'cardinality'):
        evidence = list(getattr(query, 'evidence', []) or [])
        beta = list(np.array(getattr(query, 'beta', [])).ravel())

        out = {
            'variable': [getattr(query, 'variable', None)],
            'std': [getattr(query, 'std', np.nan)],
            'intercept': [beta[0] if len(beta) >= 1 else np.nan],
        }
        for i, parent in enumerate(evidence, start=1):
            out['beta_' + str(parent)] = [beta[i] if len(beta) > i else np.nan]

        df = pd.DataFrame(out)

        # Keep simple, predictable behavior for continuous CPDs.
        if variables is not None:
            keep = [c for c in variables if c in df.columns]
            if keep:
                df = df[keep]
        if groupby is not None:
            logger.warning('Warning: groupby is ignored for continuous CPDs.')

        logger.info('\n' + tabulate(df, tablefmt="grid", headers="keys"))
        return df

    if groupby is None:
        pass
    elif ((groupby is not None) and np.any(np.isin(groupby, variables))):
        # Needs to be set to true.
        groupby = list(np.array(groupby)[np.isin(groupby, variables)])
    else:
        logger.warning('Warning: variable(s) [%s] does not exists in DAG.' %(groupby))
        groupby=None

    states = []
    getP = []
    for value_index, prob in enumerate(itertools.product(*[range(card) for card in query.cardinality])):
        states.append(prob)
        getP.append(query.values.ravel()[value_index])

    df = pd.DataFrame(data=states, columns=query.scope())
    df['p'] = getP

    # Convert the numbers into variable names
    for col in query.scope():
        df[col] = np.array(query.state_names[col])[df[col].values.astype(int)]

    # Order or filter on input variables
    if variables is not None:
        # Add Pvalue column
        variables = variables + ['p']
        df = df[variables]

    # groupby
    if groupby is not None:
        df = df.groupby(groupby).apply(lambda x: x.loc[x['p'].idxmax()])
        df.reset_index(drop=True, inplace=True)

    # Print table to screen
    logger.info('\n' + tabulate(df, tablefmt="grid", headers="keys"))
    return df

# %%
def _example_garden_model(with_cpt=True):
    """Create a Linear Gaussian Bayesian Network for the garden example.

    Parameters
    ----------
    with_cpt : bool, optional
        Whether to associate the conditional probability distributions
        with the model. The default is True.

    Returns
    -------
    model : LinearGaussianBayesianNetwork
        The garden Bayesian network.
    """
    from pgmpy.models import LinearGaussianBayesianNetwork
    from pgmpy.factors.continuous import LinearGaussianCPD

    # Define the network structure
    model = LinearGaussianBayesianNetwork([
        ('Cloud', 'Sun'),
        ('Cloud', 'Rain'),
        ('Sun', 'Temp'),
        ('Temp', 'Soil'),
        ('Rain', 'Soil'),
    ])

    if with_cpt:
        # Cloud (root node)
        cpd_cloud = LinearGaussianCPD(
            variable='Cloud',
            beta=[0],
            std=1
        )

        # Sun
        cpd_sun = LinearGaussianCPD(
            variable='Sun',
            beta=[0, -0.8],
            std=1,
            evidence=['Cloud']
        )

        # Rain
        cpd_rain = LinearGaussianCPD(
            variable='Rain',
            beta=[0, 0.7],
            std=1,
            evidence=['Cloud']
        )

        # Temperature
        cpd_temp = LinearGaussianCPD(
            variable='Temp',
            beta=[0, 0.9],
            std=1,
            evidence=['Sun']
        )

        # Soil
        cpd_soil = LinearGaussianCPD(
            variable='Soil',
            beta=[0, 0.6, 0.8],
            std=1,
            evidence=['Temp', 'Rain']
        )

        # Connect DAG with CPDs
        model.add_cpds(
            cpd_cloud,
            cpd_sun,
            cpd_rain,
            cpd_temp,
            cpd_soil
        )

    return model

# %% Model Sprinkler
def _example_sprinkler_model(with_cpt=True):
    """Create DAG-model for the sprinkler example.

    Parameters
    ----------
    with_cpt : bool, optional
        Directed Acyclic Graph (DAG).. The default is True.

    Returns
    -------
    model.

    """
    # Define the network structure
    model = DiscreteBayesianNetwork([('Cloudy', 'Sprinkler'),
                           ('Cloudy', 'Rain'),
                           ('Sprinkler', 'Wet_Grass'),
                           ('Rain', 'Wet_Grass')])

    if with_cpt:
        # Cloudy
        cpt_cloudy = TabularCPD(variable='Cloudy', variable_card=2, values=[[0.5], [0.5]])
        # Sprinkler
        cpt_sprinkler = TabularCPD(variable='Sprinkler', variable_card=2,
                                   values=[[0.5, 0.9], [0.5, 0.1]],
                                   evidence=['Cloudy'], evidence_card=[2])
        # Rain
        cpt_rain = TabularCPD(variable='Rain', variable_card=2,
                              values=[[0.8, 0.2], [0.2, 0.8]],
                              evidence=['Cloudy'], evidence_card=[2])
        # Wet Grass
        cpt_wet_grass = TabularCPD(variable='Wet_Grass', variable_card=2,
                                   values=[[1, 0.1, 0.1, 0.01],
                                           [0, 0.9, 0.9, 0.99]],
                                   evidence=['Sprinkler', 'Rain'],
                                   evidence_card=[2, 2])
        # Connect DAG with CPTs
        # Associating the parameters with the model structure.
        model.add_cpds(cpt_cloudy, cpt_sprinkler, cpt_rain, cpt_wet_grass)

    return model


# %% Make directed graph from adjmatrix
def to_undirected(adjmat):
    """Transform directed adjacency matrix to undirected.

    Parameters
    ----------
    adjmat : np.array()
        Adjacency matrix.

    Returns
    -------
    Directed adjacency matrix : pd.DataFrame()
        Converted adjmat with undirected edges.

    """
    num_rows=adjmat.shape[0]
    num_cols=adjmat.shape[1]
    adjmat_directed=np.zeros((num_rows, num_cols), dtype=int)
    tmpadjmat=adjmat.astype(int)

    for i in range(num_rows):
        for j in range(num_cols):
            adjmat_directed[i, j] = tmpadjmat.iloc[i, j] + tmpadjmat.iloc[j, i]

    adjmat_directed=pd.DataFrame(index=adjmat.index, data=adjmat_directed, columns=adjmat.columns, dtype=bool)
    return(adjmat_directed)


# %% Comparison of two networks
def compare(model1,
            model2,
            pos=None,
            title1='DAG by model 1',
            title2='DAG by model 2',
            edge_label='auto',
            params_static={},
            figsize=(10,10),
            confusion_matrix=True,
            side_by_side=False,
            showfig=True,
            ):
    """Compare networks of two models.

    Parameters
    ----------
    model1 : dict
        Results of model 1.
    model2 : dict
        Results of model 2.
    pos : graph, optional
        Coordinates of the network. If there are provided, the same structure will be used to plot the network.. The default is None.
    showfig : bool, optional
        plot figure. The default is True.
    figsize : tuple, optional
        Figure size.. The default is (15,8).

    Returns
    -------
    tuple containing (scores, adjmat_diff)
        scores : Score of differences between the two input models.
        adjmat_diff : Adjacency matrix depicting the differences between the two input models.

    """
    params_static['figsize'] = figsize
    scores, adjmat_diff = bn.network.compare(model1, model2, pos=pos, showfig=showfig, width=figsize[0], height=figsize[1], side_by_side=side_by_side, title1=title1, title2=title2, edge_label=edge_label, confusion_matrix=confusion_matrix)
    # return
    return scores, adjmat_diff

# %%
def topological_sort(adjmat, start=None):
    """Topological sort.

    Topological sort overview
    -------------------------
    Get nodes list in the topological sort order.

    Parameters
    ----------
    adjmat: pd.DataFrame or bnlearn object.
        Adjacency matrix.
    start: str, optional
        Start position. The default is None and the whole network is examined.

    Returns
    -------
    list
        Topological sort order.

    Example
    -----------
    import bnlearn as bn
    DAG = bn.fetch('sprinkler')
    bn.topological_sort(DAG, 'Rain')
    bn.topological_sort(DAG)


    References
    ----------
    https://stackoverflow.com/questions/47192626/deceptively-simple-implementation-of-topological-sorting-in-python

    """
    # Convert to adjmat
    if isinstance(adjmat, dict):
        adjmat = adjmat.get('adjmat', None)
    elif np.all(np.isin(adjmat.columns, ['source', 'target', 'weight'])):
        adjmat = vec2adjmat(adjmat['source'], adjmat['target'])

    # Convert to graph
    graph = adjmat2dict(adjmat)
    # Do the topological sort
    seen = set()
    stack = []    # path variable is gone, stack and order are new
    order = []    # order will be in reverse order at first
    if start is None:
        q = list(graph)
    else:
        q = [start]
    while q:
        v = q.pop()
        if v not in seen:
            seen.add(v)  # no need to append to path any more
            q.extend(graph[v])

            while stack and v not in graph[stack[-1]]:  # new stuff here!
                order.append(stack.pop())
            stack.append(v)

    return stack + order[::-1]


# %% Example data
def import_DAG(filepath='sprinkler', CPD=True, checkmodel=True):
    """Deprecated. Use `bn.fetch()` instead."""
    logger.warning(
        "import_DAG() is deprecated and will be removed in a future version. "
        "Use bn.fetch() instead."
    )
    return fetch(name=filepath, with_cpt=CPD, checkmodel=checkmodel)

def example(data='sprinkler', url=None, sep=',', n=10000):
    """Deprecated. Use `bn.fetch(..., as_dataframe=True)` instead."""
    logger.warning(
        "example() is deprecated and will be removed in a future version. "
        "Use bn.fetch(name, as_dataframe=True) instead."
    )
    return fetch(name=data, as_dataframe=True, n=n, url=url, sep=sep)

def fetch(name='sprinkler', as_dataframe=False, n=10000, with_cpt=True, checkmodel=True, url=None, sep=','):
    """Load example models or datasets.

    Parameters
    ----------
    name : str, default 'sprinkler'
        Name of the example or path to a .bif file.
        Pre-defined examples:
            - Discrete: 'sprinkler', 'alarm', 'andes', 'asia', 'sachs', 'water'
            - Continuous: 'auto_mpg'
        You can also provide a path to a .bif file.

    as_dataframe : bool, default False
        - False → return model (dict with 'model' and 'adjmat')
        - True  → return a pandas DataFrame

    n : int, default 10000
        Number of samples to generate when `as_dataframe=True`.

    with_cpt : bool, default True
        Include Conditional Probability Tables in the model.

    checkmodel : bool, default True
        Validate the model structure and CPTs.

    url : str, optional
        Custom URL (used for some datasets).

    sep : str, default ','
        Separator for custom files.

    Returns
    -------
    dict or pd.DataFrame
        - If as_dataframe=False: {'model': BayesianNetwork, 'adjmat': pd.DataFrame}
        - If as_dataframe=True : pd.DataFrame

    Examples
    --------
    >>> # Load model
    >>> import bnlearn as bn
    >>> model = bn.fetch('asia')
    >>> model = bn.fetch('asia', with_cpt=True)

    >>> # Load dataset
    >>> df = bn.fetch('asia', as_dataframe=True)
    >>> df = bn.fetch('asia', as_dataframe=True, n=5000)
    >>> df = bn.fetch('titanic', as_dataframe=True)

    >>> # Load from bif file
    >>> model = bn.fetch('path/to/model.bif')
    """

    # -------------------------------------------------
    # 1. Return DataFrame (old example() behavior)
    # -------------------------------------------------
    if as_dataframe:
        # Discrete examples → sample from the model
        if name in ['alarm', 'andes', 'asia', 'sachs', 'water']:
            try:
                model_dict = fetch(name, as_dataframe=False, with_cpt=True, checkmodel=False)
                df = bn.sampling(model_dict, n=n)
            except Exception as e:
                logger.error(f'Error loading data: {e}')
                df = None
        else:
            # Continuous / other examples
            params = {'n_samples': n}
            df = dz.get(name, url=url, sep=sep, params=params)

        return df

    # -------------------------------------------------
    # 2. Return Model (old fetch() behavior)
    # -------------------------------------------------
    out = {}
    model = None
    logger.info(f'Import <{name}>')

    if name == 'sprinkler':
        model = _example_sprinkler_model(with_cpt=with_cpt)
    elif name in ['asia', 'alarm', 'andes', 'sachs', 'water']:
        dataproperties = dz.get_dataproperties(name)
        PATH_TO_DATA = dataproperties['curpath']
        bif_file = os.path.join(PATH_TO_DATA, name + '.bif')

        if not os.path.isfile(bif_file):
            PATH_TO_DATA = dz.download_from_url(dataproperties['filename'], url=dataproperties['url'])
            _ = dz.unzip(PATH_TO_DATA)
            bif_file = os.path.join(PATH_TO_DATA, name + '.bif')

        model = _bif2bayesian(bif_file)
    elif name == 'garden':
        model = _example_garden_model(with_cpt=with_cpt)
    else:
        # Assume it's a file path
        if os.path.isfile(name):
            model = _bif2bayesian(name)
        else:
            logger.error(f'File or example does not exist: {name}')
            return out

    # Create adjacency matrix
    adjmat = dag2adjmat(model)

    out['model'] = model
    out['adjmat'] = adjmat

    # Optional model check
    if model is not None and with_cpt and checkmodel:
        check_model(out['model'])
        if logger.isEnabledFor(logging.DEBUG):
            print_CPD(out)

    return out

# %% Pre-processing of input raw dataset
def df2onehot(df, y_min=10, perc_min_num=0.8, dtypes='pandas', excl_background=None):
    """Convert dataframe to one-hot matrix.

    Parameters
    ----------
    df : pd.DataFrame()
        Input dataframe for which the rows are the features, and colums are the samples.
    dtypes : list of str or 'pandas', optional
        Representation of the columns in the form of ['cat','num']. By default the dtype is determiend based on the pandas dataframe.
    y_min : int [0..len(y)], optional
        Minimal number of sampels that must be present in a group. All groups with less then y_min samples are labeled as _other_ and are not used in the enriching model. The default is None.
    perc_min_num : float [None, 0..1], optional
        Force column (int or float) to be numerical if unique non-zero values are above percentage. The default is None. Alternative can be 0.8

    Returns
    -------
    pd.DataFrame()
        One-hot dataframe.

    """
    from df2onehot import df2onehot as df2hot

    # Convert dataframe to onehot by keeping only categorical variables.
    out = df2hot(df, y_min=y_min, perc_min_num=perc_min_num, dtypes=dtypes, excl_background=excl_background, hot_only=True)
    # Numerical
    df_num = out['numeric'].iloc[:, out['dtypes']=='cat']
    df_num = df_num.astype(int)
    # One-hot
    df_hot = out['onehot']
    df_hot.columns = df_hot.columns.str.replace('_4.0', '_4', regex=True)
    df_hot.columns = df_hot.columns.str.replace('_3.0', '_3', regex=True)
    df_hot.columns = df_hot.columns.str.replace('_2.0', '_2', regex=True)
    df_hot.columns = df_hot.columns.str.replace('_1.0', '_1', regex=True)
    df_hot.columns = df_hot.columns.str.replace('_0.0', '_0', regex=True)

    return df_hot, df_num


def _filter_df(adjmat, df):
    """Adjacency matrix and dataframe columns are checked for consistency."""
    remcols = df.columns[~np.isin(df.columns.values, adjmat.columns.values)].values
    if len(remcols)>0:
        logger.info('Removing columns from dataframe to make consistent with DAG [%s]' %(remcols))
        df.drop(labels=remcols, axis=1, inplace=True)
    return df


# %% Make prediction in inference model
def predict(model, df, variables, to_df=True, method='max'):
    """Predict on data from a Bayesian network.

    Predict overview
    ----------------
    The inference on the dataset is performed sample-wise by using all the available nodes as evidence (obviously, with the exception of the node whose values we are predicting).
    The states with highest probability are returned.

    Parameters
    ----------
    model : Object
        An object of class from bn.fit.
    df : pd.DataFrame
        Each row in the DataFrame will be predicted
    variables : str or list of str
        The label(s) of node(s) to be predicted.
    to_df : Bool, (default is True)
        The output is converted to dataframe output. Note that this heavily impacts the speed.
    method : str
        The method that is used to select the for the inferences.
        'max' : Return the variable values based on the maximum probability.
        None : Returns all Probabilities

    Returns
    -------
    P : dict or DataFrame
        Predict() returns a dict with the evidence and states that resulted in the highest probability for the input variable.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>>
    >>> # Make single inference
    >>> query = bn.inference.fit(model, variables=['Rain', 'Cloudy'], evidence={'Wet_Grass':1})
    >>> print(query)
    >>> print(bn.query2df(query))
    >>>
    >>> # Lets create an example dataset with 100 samples and make inferences on the entire dataset.
    >>> df = bn.sampling(model, n=1000)
    >>>
    >>> # Each sample will be assesed and the states with highest probability are returned.
    >>> Pout = bn.predict(model, df, variables=['Rain', 'Cloudy'])
    >>>
    >>> print(Pout)
    >>> #     Cloudy  Rain         p
    >>> # 0        0     0  0.647249
    >>> # 1        0     0  0.604230
    >>> # ..     ...   ...       ...
    >>> # 998      0     0  0.604230
    >>> # 999      1     1  0.878049

    """
    if not isinstance(df, pd.DataFrame): raise Exception('[bnlearn] >Error: Input requires a pd.DataFrame.')
    if not isinstance(model, dict): raise Exception('[bnlearn] >Error: Input requires a dict that contains the key: model.')
    if isinstance(variables, str): variables=[variables]
    # Remove columns that are used as priors
    dfX = df.loc[:, ~np.isin(df.columns.values, variables)]
    logger.info('Remaining columns for inference: %d' %(dfX.shape[1]))
    # Get only the unique records in the DataFrame to reduce computation time.
    dfU = dfX.drop_duplicates()
    dfU.reset_index(drop=True, inplace=True)
    # Make empty array
    P = np.array([None] *dfX.shape[0])

    evidences = list(map(lambda x: dfU.iloc[x, :].to_dict(), range(dfU.shape[0])))
    desc = f'{log_prefix()} Make predictions'
    dfU_shape = dfU.shape[1]
    # for i in tqdm(range(dfU.shape[0])):
    for evidence in tqdm(evidences, disable=disable_tqdm(), desc=desc):
        # Get input data and create a dict.
        # evidence = dfU.iloc[i, :].to_dict()
        # Do the inference.
        query = bn.inference.fit(model, variables=variables, evidence=evidence, to_df=False)
        # Find original location of the input data.
        # loc = np.sum((dfX==dfU.iloc[i, :]).values, axis=1)==dfU_shape
        loc = np.sum(dfX.values==[*evidence.values()], axis=1)==dfU_shape
        # Store inference
        P[loc] = _get_prob(query, method=method)

    # Make list
    P = list(P)
    # Make dataframe
    if to_df: P = pd.DataFrame(P)
    return P


# %%
def _get_prob(query, method='max'):
    if method=='max':
        # Setup all combinations
        possible_values = query.state_names.values()
        allcomb = np.array(list(itertools.product(*possible_values)))
        # Get highest P-value and gather data
        Pq = query.values.flatten()
        idx = np.argmax(Pq)
        comb = allcomb[idx]
        p = Pq[idx]
        # Store in dict
        out = dict(zip(query.variables, comb))
        out['p']=p
    else:
        out = bn.query2df(query).to_dict()
    return out


# %% Save model
def save(model, filepath='bnlearn_model.pkl', overwrite=False):
    """Save learned model in pickle file.

    Parameters
    ----------
    filepath : str, (default: 'bnlearn_model.pkl')
        Pathname to store pickle files.
    overwrite : bool, (default=False)
        Overwite file if exists.

    Returns
    -------
    bool : [True, False]
        Status whether the file is saved.

    """
    if (filepath is None) or (filepath==''):
        filepath = 'bnlearn_model.pkl'
    if filepath[-4:] != '.pkl':
        filepath = filepath + '.pkl'
    filepath = str(Path(filepath).absolute())

    # Store data
    # storedata = {}
    # storedata['model'] = model
    # Save
    status = pypickle.save(filepath, model, overwrite=overwrite)
    # return
    return status


# %% Load model.
def load(filepath='bnlearn_model.pkl'):
    """Load learned model.

    Parameters
    ----------
    filepath : str
        Pathname to stored pickle files.

    Returns
    -------
    Object.

    """
    if (filepath is None) or (filepath==''):
        filepath = 'bnlearn_model.pkl'
    if filepath[-4:]!='.pkl':
        filepath = filepath + '.pkl'
    filepath = str(Path(filepath).absolute())

    # Load
    # mods = pypickle.validate_modules(filepath)
    model = pypickle.load(filepath, validate=['builtins.int'])

    # Models pickled under pgmpy 0.x (bnlearn<=0.13.x) resolve to pgmpy 1.x's bare
    # tombstone classes: unpickling succeeds silently but returns a half-broken
    # object that fails unpredictably later, so refuse it here with a clear message.
    if isinstance(model, dict):
        loaded_model = model.get('model', None)
        if type(loaded_model).__name__ in ('BayesianNetwork', 'MarkovNetwork') and type(loaded_model).__module__.startswith('pgmpy'):
            logger.error('Error: [%s] was saved with bnlearn<=0.13.x (pgmpy 0.x) and cannot be loaded under pgmpy>=1.0. Re-learn and re-save the model with the current version, or load it using an older release: <pip install "bnlearn<0.14">' %(filepath))
            return None

    # Store in self
    if model is not None:
        return model
    else:
        logger.warning('WARNING: Could not load data from [%s]' %(filepath))
# %% Compute Pvalues using independence test.
def independence_test(model, df, test="chi_square", alpha=0.05, prune=False):
    """Compute edge strength using test statistic.

    Description
    -----------
    Compute the edge strength using a statistical test of independence based using the model structure (DAG) and the data.
    For the pairs in the DAG (either by structure learning or user-defined), an statistical test is performed.
    Any two variables are associated if the test's p-value < significance_level.

    Parameters
    ----------
    model: Instance of bn.structure_learning.
        The (learned) model which needs to be tested.
    df: pandas.DataFrame instance
        The dataset against which to test the model structure.
    test: str or function
        The statistical test to compute associations.
            * chi_square
            * g_sq
            * log_likelihood
            * freeman_tuckey
            * modified_log_likelihood
            * neyman
            * cressie_read
    alpha: float
        A value between 0 and 1. If p_value < significance_level, the variables are
        considered uncorrelated.
    prune: bool (default: False)
        True: Keep only edges that are significant (<=alpha) based on the independence test.

    Returns
    -------
    df: pandas.DataFrame instance
        The dataset against which to test the model structure.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch(name='asia', as_dataframe=True)
    >>>
    >>> # Structure learning of sampled dataset
    >>> model = bn.structure_learning.fit(df)
    >>>
    >>> # Compute arc strength
    >>> model = bn.independence_test(model, df, test='chi_square')
    >>> print(model['independence_test'])
    >>>
    >>>       source     target  stat_test       p_value  chi_square  dof
    >>> 0     Cloudy  Sprinkler       True  8.383708e-53  233.906474    1
    >>> 1  Sprinkler  Wet_Grass       True  1.196919e-23  100.478455    1
    >>> 2       Rain     Cloudy       True  1.080606e-87  394.061629    1
    >>> 3       Rain  Wet_Grass       True  3.886511e-64  285.901702    1

    Notes
    -----
    ``model['independence_test']`` is a DataFrame with columns
    ``source``, ``target``, ``stat_test``, ``p_value``, ``<test>``, ``dof``.
    Plotting uses ``edge_label='p_value'`` or ``'logp'``.

    """
    # Imports
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.base import DAG
    from lingam import DirectLiNGAM, ICALiNGAM

    # Set params
    if model.get('model', None) is None: raise ValueError('[bnlearn]> No model detected.')
    if not isinstance(model['model'], (DAG, DiscreteBayesianNetwork, DirectLiNGAM, ICALiNGAM)): raise ValueError(f"[bnlearn]> model must be an instance of pgmpy.base.DAG or pgmpy.models.DiscreteBayesianNetwork. Got {type(model['model'])}")
    if not isinstance(df, pd.DataFrame): raise ValueError(f"[bnlearn]> data must be a pandas.DataFrame instance. Got {type(df)}")
    if isinstance(model['model'], (DAG, DiscreteBayesianNetwork)):
        if not np.all(np.isin(model['model'].nodes(), df.columns)): raise ValueError(f"[bnlearn]> Missing columns in data. Can't find values for the following variables: {set(model['model'].nodes()) - set(df.columns)}")

    # Get a copy of the model
    model_update = copy.deepcopy(model)

    if isinstance(model['model'], (DirectLiNGAM, ICALiNGAM)):
        logger.info(f'Compute edge strength with {model["config"]["method"]}')
        test = 'direct-lingam'

        # Extract info from the independence_p_values
        p_value = pd.DataFrame(model_update['model'].get_error_independence_p_values(df), columns=df.columns.values, index=df.columns.values)
        p_value = p_value.reindex(index=model['adjmat'].index, columns=model['adjmat'].columns)
        p_value = p_value[p_value * model['adjmat'].abs() > 0].fillna(value=1)

        independence_test = bn.adjmat2vec(p_value, min_weight=0)
        independence_test.rename(columns={'weight': 'p_value'}, inplace=True)
        independence_test['stat_test'] = independence_test['p_value'] <= alpha
        independence_test['dof'] = 1
        # LiNGAM does not return a classical test statistic; keep column for schema parity
        independence_test[test] = np.nan
        model_update['independence_test'] = normalize_independence_frame(independence_test, test_name=test)
    else:
        logger.info(f'Compute edge strength with {test}')
        statistical_test = eval(test)
        results = []
        for i, j in model_update['model_edges']:
            test_result = statistical_test(X=i, Y=j, Z=[], data=df, boolean=False, significance_level=alpha)
            # test_result: (statistic, p_value, dof) when boolean=False
            results.append({
                'source': i,
                'target': j,
                'stat_test': test_result[1] <= alpha,
                'p_value': test_result[1],
                test: test_result[0],
                'dof': test_result[2],
            })
        model_update['independence_test'] = normalize_independence_frame(pd.DataFrame(results), test_name=test)

    # Remove not significant edges
    if prune and len(model_update['model_edges']) > 0:
        model_update = _prune(model_update, test, alpha)

    return model_update


# %% Remove not significant edges.
def _prune(model, test, alpha):

    # Prune based on significance alpha
    if model.get('independence_test', None) is not None:
        # Find the none significant associations.
        Irem = ~model['independence_test']['stat_test']
        idxrem = np.where(Irem)[0]

        if len(idxrem)>0:
            logger.info(f'{sum(Irem)} edges are removed with P-value > {alpha} based on {test}')
            # Keek only the significant edges from the test statistics
            model['independence_test'] = model['independence_test'].loc[~Irem, :]
            model['independence_test'].reset_index(inplace=True, drop=True)
            model['model_edges'] = list(zip(model['independence_test']['source'], model['independence_test']['target']))
            # Update adjmat
            correction_matrix = bn.vec2adjmat(model['independence_test']['source'], model['independence_test']['target'])
            # Sort the correction_matrix index and columns to match adjmat
            correction_matrix = correction_matrix.reindex(index=model['adjmat'].index, columns=model['adjmat'].columns)
            # Update the adjmat
            model['adjmat'] = model['adjmat'] * correction_matrix
            # Fill all NaN with zeros
            model['adjmat'].fillna(value=0, inplace=True)

    # Return
    return model


# %% Compute structure scores.
def structure_scores(model, df, scoring_method='auto', **kwargs):
    """Compute structure scores.

    Each model can be scored based on its structure. However, the score doesn't have very straight forward
    interpretebility but can be used to compare different models. A higher score represents a better fit.
    This method only needs the model structure to compute the score. The structure score functionality
    can be found here: :func:`bnlearn.bnlearn.structure_scores`.

    Parameters
    ----------
    model: The bnlearn instance such as pgmpy.base.DAG or pgmpy.models.BayesianNetwork
        The model whose score needs to be computed.

    df: pd.DataFrame instance
        The dataset against which to score the model.

    scoring_method: str ( k2 | bdeu | bds | bic )
        The following four scoring methods are supported currently: 1) K2Score
        2) BDeuScore 3) BDsScore 4) BicScore

    kwargs: kwargs
        Any additional parameters parameters that needs to be passed to the
        scoring method.

    Returns
    -------
    Model score: float
        A score value for the model.

    Examples
    --------
    >>> import bnlearn as bn
    >>> # Load example dataset
    >>>
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> edges = [('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain'), ('Sprinkler', 'Wet_Grass'), ('Rain', 'Wet_Grass')]
    >>>
    >>> # Make the Bayesian DAG
    >>> DAG = bn.make_DAG(edges)
    >>> model = bn.parameter_learning.fit(DAG, df)
    >>>
    >>> # Structure scores are stored in the model dictionary.
    >>> model['structure_scores']
    >>>
    >>> # Compute the structure score for as specific scoring-method.
    >>> bn.structure_scores(model, df, scoring_method="bic")
    """
    method = None
    selected_score = None
    show_message = True
    scores = {}
    adjmat = None
    model_edges = None

    d_scores = ['k2', 'bic', 'bdeu', 'bds']
    g_scores = ['loglik-g', 'aic-g', 'bic-g']
    cg_scores = ['bic-cg', 'aic-cg', 'loglik-cg']

    # Get models and method
    if isinstance(model, dict):
        config = model.get('config', {})
        method = config.get('method')
        selected_score = config.get('scoring')
        adjmat = model.get('adjmat', None)
        model_edges = model.get('model_edges', None)
        model = model.get('model', None)

    if scoring_method is not None and isinstance(scoring_method, str) and scoring_method != 'auto':
        scoring_method = [scoring_method]
    if scoring_method=='auto' and (selected_score in g_scores):
        # scoring_method = [selected_score]
        scoring_method = g_scores
    elif scoring_method=='auto' and (method in ('cg', 'conditional-gaussian') or (selected_score in cg_scores)):
        scoring_method = cg_scores
    else:
        scoring_method=d_scores

    logger.info('Compute structure scores [%s] for model comparison (higher is better).' % (', '.join(scoring_method)))
    # Return if method not supported
    if np.any(np.isin(method, ['cs', 'constraintsearch'])):
        logger.warning('Warning: Structure scoring could not be computed. Method [%s] not supported.' %(method))
        return scores

    # After parameter_learning.fit(..., methodtype='cg') the stored model is the
    # discrete subgraph only. CG scores need the full mixed structure; rebuild
    # from adjmat / model_edges when available.
    if method in ('cg', 'conditional-gaussian') and adjmat is not None:
        edges = model_edges if model_edges is not None else adjmat2vec(adjmat)[['source', 'target']].values.tolist()
        model = DiscreteBayesianNetwork(edges)
        model.add_nodes_from(adjmat.columns.values)

    if model is not None and np.all(np.isin(model.nodes, df.columns)):
        cols = list(model.nodes)
        df = copy.deepcopy(df[cols])
    else:
        logger.error(f'Error: Nodes in model and Dataframe does not match: {set(list(model.nodes))-set(df.columns)}')
    # Compute structure scores
    if model is not None:
        for s in scoring_method:
            try:
                if s in g_scores:
                    scoring_object, _ = bn.structure_learning.SetScoringType(df, s, **kwargs)
                    scores[s] = scoring_object.score(model)
                elif s in cg_scores:
                    pgmpy_name = 'll-cg' if s == 'loglik-cg' else s
                    scores[s] = StructureScore(scoring_method=pgmpy_name).evaluate(df, model)
                else:
                    # pgmpy 1.x disambiguated 'bic'/'aic' into discrete ('-d') and gaussian ('-g') variants; keep accepting the historic names.
                    scores[s] = StructureScore(scoring_method={'bic': 'bic-d', 'aic': 'aic-d'}.get(s, s)).evaluate(df, model)
            except (ValueError, TypeError, np.linalg.LinAlgError, AttributeError) as e:
                if show_message:
                    logger.warning(f'{e}')
                    logger.warning(f'Can not compute [{s}] score. <skip>')
                    show_message=False
    # Return
    return scores


#%%
def get_parents(edges, isolated_nodes=None):
    """
    Build a dictionary mapping each node to its list of parents based on edges.

    Parameters
    ----------
    edges : list of tuple
        A list of (parent, child) tuples defining the DAG structure.
    isolated_nodes : list, optional
        Nodes that should be part of the DAG but that have no incoming or
        outgoing edges (i.e., they do not appear in ``edges``). These are
        added to the returned dictionary with an empty parent list.

    Returns
    -------
    dict
        A dictionary mapping each node to its list of parents. Nodes with no parents are included with an empty list.

    Examples
    --------
    >>> # Import library
    >>> import bnlearn as bn
    >>> #
    >>> edges = [('Cloudy', 'Rain'), ('Cloudy', 'Sprinkler')]
    >>> bn.get_parents(edges)
    >>> # {'Rain': ['Cloudy'], 'Sprinkler': ['Cloudy'], 'Cloudy': []}
    >>> #
    >>> # Also register a node that has no edges at all
    >>> bn.get_parents(edges, isolated_nodes=['Windy'])
    >>> # {'Rain': ['Cloudy'], 'Sprinkler': ['Cloudy'], 'Cloudy': [], 'Windy': []}

    """
    parent_dict = defaultdict(list)
    all_nodes = set()
    for parent, child in edges:
        parent_dict[child].append(parent)
        all_nodes.update([parent, child])
    if isolated_nodes is not None:
        all_nodes.update(isolated_nodes)
    for node in all_nodes:
        parent_dict.setdefault(node, [])
    return dict(parent_dict)


def probs_rulebook(node, rulebook, variable_card, all_combos):
    """
    Generate probability values for a node using a rulebook.

    Parameters
    ----------
    node : str
        The node name.
    rulebook : dict
        A dictionary mapping node names to callable functions that return probabilities.
    variable_card : int
        Number of possible values the node can take.
    all_combos : list of tuple
        All possible combinations of parent values.

    Returns
    -------
    list of list
        A 2D list where each sublist contains probabilities for a node state across all parent configurations.

    Raises
    ------
    ValueError
        If the rule function does not return a float or a list of correct length.

    Examples
    --------
    >>> # Import library
    >>> import bnlearn as bn
    >>> #
    >>> def rule(c): return [0.7, 0.2, 0.1] if c == 0 else [0.2, 0.5, 0.3]
    >>> bn.probs_rulebook('Sprinkler', {'Sprinkler': rule}, 3, [(0,), (1,)])
    >>> # [[0.7, 0.2], [0.2, 0.5], [0.1, 0.3]]

    """
    rule_func = rulebook[node]
    raw_probs = []
    for combo in all_combos:
        out = rule_func(*combo)
        if isinstance(out, (float, int)):
            row = [1 - out, out]
        elif isinstance(out, (list, tuple)) and len(out) == variable_card:
            row = list(out)
        else:
            raise ValueError(f"[bnlearn] >Rule for '{node}' must return float or list of len {variable_card}")
        raw_probs.append(row)
    probs = list(map(list, zip(*raw_probs)))
    return probs


def generate_cpt(node, parents, variable_card=2, rulebook=None):
    """
    Generate a TabularCPD object for a given node.

    Parameters
    ----------
    node : str
        The name of the node.
    parents : list of str
        List of parent nodes.
    variable_card : int, optional
        Number of possible values the node can take (default is 2).
    rulebook : dict, optional
        Dictionary of {node: callable} to generate conditional probabilities.

    Returns
    -------
    TabularCPD
        A pgmpy TabularCPD object representing the CPT for the node.

    Examples
    --------
    >>> # Import library
    >>> import bnlearn as bn
    >>> #
    >>> edges = [('Cloudy', 'Rain'), ('Cloudy', 'Sprinkler')]
    >>> parents = bn.get_parents(edges)
    >>> # {'Rain': ['Cloudy'], 'Sprinkler': ['Cloudy'], 'Cloudy': []}
    >>> #
    >>> # Generate the CPTs
    >>> cpt_Rain = bn.generate_cpt('Rain', parents.get('Rain'), variable_card=2)
    >>> cpt_Sprinkler = bn.generate_cpt('Sprinkler', parents.get('Sprinkler'), variable_card=4)
    >>> #
    >>> # Create DAG with default CPD values
    >>> DAG = bn.make_DAG(edges, CPD=[cpt_Rain, cpt_Sprinkler])
    >>> bn.plot(DAG)

    Examples
    --------
    >>> # Example with DBN
    >>> #
    >>> # Import library
    >>> import bnlearn as bn
    >>> #
    >>> edges = [('Cloudy', 'Rain'), ('Cloudy', 'Sprinkler')]
    >>> edges = bn.convert_edges_with_time_slice(edges)
    >>> #
    >>> # Get parents
    >>> parents = bn.get_parents(edges)
    >>> # {('Rain', 0): [('Cloudy', 0)], ('Sprinkler', 0): [('Cloudy', 0)], ('Cloudy', 0): []}
    >>> #
    >>> # Generate the CPTs
    >>> cpt_Rain = bn.generate_cpt(('Rain', 0), parents.get(('Rain', 0)), variable_card=2)
    >>> cpt_Sprinkler = bn.generate_cpt(('Sprinkler', 0), parents.get(('Sprinkler', 0)), variable_card=2)
    >>> cpt_Cloudy = bn.generate_cpt(('Cloudy', 0), parents.get(('Cloudy', 0)), variable_card=2)
    >>> #
    >>> # Create DAG with default CPD values
    >>> DAG = bn.make_DAG(edges, CPD=None)
    >>> DAG = bn.make_DAG(edges, CPD=[cpt_Rain, cpt_Sprinkler, cpt_Cloudy])
    >>> bn.plot(DAG)

    """
    parents = parents or []
    n_parents = len(parents)
    parent_card = [variable_card] * n_parents
    all_combos = list(product(range(variable_card), repeat=n_parents))
    n_combos = len(all_combos)

    if rulebook and node in rulebook:
        probs = probs_rulebook(node, rulebook, variable_card, all_combos)
    else:
        probs = [[1 / variable_card] * n_combos for _ in range(variable_card)]

    cpt = TabularCPD(variable=node,
                     variable_card=variable_card,
                     values=probs,
                     evidence=parents if parents else None,
                     evidence_card=parent_card if parents else None)

    logger.info(f'CPT for {node}:')
    print(cpt)

    return cpt


def build_cpts_from_structure(edges, variable_card=2, rulebook=None, methodtype=None, isolated_nodes=None):
    """
    Automatically generates placeholder CPTs for all nodes in a network structure.

    Parameters
    ----------
    edges : list of tuple
        A list of (parent, child) edges defining the structure of the network.
    variable_card : int, optional
        The number of values each variable can take (default is 2).
    rulebook : dict, optional
        A dictionary of {node: callable} functions returning probabilities.
        Each function must return either a float (binary) or a list of probabilities summing to 1.
    isolated_nodes : list, optional
        Nodes that have no incoming or outgoing edges but that should still be
        part of the model (and therefore need a placeholder marginal CPT).

    Returns
    -------
    list of TabularCPD
        A list of TabularCPD objects representing the conditional probability tables for each node.

    Examples
    --------
    >>> import bnlearn as bn
    >>> edges = [('Cloudy', 'Sprinkler'), ('Cloudy', 'Rain')]
    >>> #
    >>> CPD = bn.build_cpts_from_structure(edges)
    >>> # [<TabularCPD for Cloudy>, <TabularCPD for Sprinkler>, <TabularCPD for Rain>]
    >>> #
    >>> # Create DAG with default CPD values
    >>> DAG = bn.make_DAG(edges, CPD=CPD)
    >>> bn.plot(DAG)
    >>> #
    >>> # Include a node that has no edges at all
    >>> CPD = bn.build_cpts_from_structure(edges, isolated_nodes=['Windy'])

    """
    logger.info('Auto generate placeholders for the CPTs.')
    # Convert edges with time for DBN
    if methodtype=='DBN' and not has_valid_time_slice(edges):
        edges = convert_edges_with_time_slice(edges)
        if isolated_nodes is not None:
            raise ValueError('[bnlearn] >isolated_nodes is not yet supported for methodtype="DBN".')

    cpts = []
    parents_map = get_parents(edges, isolated_nodes=isolated_nodes)

    for node, parents in parents_map.items():
        cpt = generate_cpt(node, parents, variable_card=variable_card, rulebook=rulebook)
        cpts.append(cpt)

    return cpts


# %% System information helper

def system_info():
    """Print system information useful for debugging bnlearn issues."""
    import sys
    import platform
    import joblib
    import numpy as np
    import networkx as nx
    import matplotlib
    import pgmpy
    import bnlearn as bn

    # Detect forced backend due to Windows + Python >= 3.12 fix
    _is_windows = platform.system() == "Windows"
    _forced_threading = False
    if _is_windows and sys.version_info.minor >= 12:
        _forced_threading = True

    print("\n[bnlearn]  System Information")
    print("--------------------------------------------------")
    print(f"OS                : {platform.system()} {platform.release()}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"bnlearn version   : {bn.__version__}")
    print(f"pgmpy version     : {pgmpy.__version__}")
    print(f"numpy version     : {np.__version__}")
    print(f"networkx version  : {nx.__version__}")
    print(f"matplotlib version: {matplotlib.__version__}")
    print(f"joblib version    : {joblib.__version__}")
    print("--------------------------------------------------")

    # Joblib backend detection
    try:
        backend = joblib.parallel.get_active_backend()[0]
    except Exception:
        backend = "unknown"

    print(f"Joblib backend: {backend}")

    if _forced_threading:
        print("Forced threading backend (Windows + Python ≥ 3.12 hotfix active)")

    print("--------------------------------------------------\n")
