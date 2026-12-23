"""Set the parameters of continuous and mixed networks by hand. Used by bn.make_DAG(edges, CPD={...}).

The result has the same form as the output of bn.parameter_learning.fit(), so that inference, sampling, prediction and
imputation work in the same manner.
"""
# ------------------------------------
# Name        : custom_fit.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import itertools
import logging

import networkx as nx
import numpy as np
from pgmpy.factors.continuous import LinearGaussianCPD
from pgmpy.factors.discrete import TabularCPD
from pgmpy.models import DiscreteBayesianNetwork, LinearGaussianBayesianNetwork

import bnlearn as bn

logger = logging.getLogger(__name__)


def make_model(edges, nodes, params):
    """Make a continuous or mixed network from the parameters of each node.

    Parameters
    ----------
    edges : list
        Edges in the form of [('A','B'), ('B','C')].
    nodes : list
        Nodes without edges.
    params : dict
        Parameters of each node, see CPD in bn.make_DAG().

    Returns
    -------
    dict
        Same keys as the output of bn.parameter_learning.fit().
    """
    graph = nx.DiGraph(edges)
    graph.add_nodes_from(nodes)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError('[bnlearn] >The edges contain a cycle.')
    if set(params) != set(graph.nodes):
        raise ValueError('[bnlearn] >Every node needs parameters. Without parameters: %s. Not in the network: %s.' % (sorted(set(graph.nodes) - set(params), key=str), sorted(set(params) - set(graph.nodes), key=str)))
    parents = {name: list(graph.predecessors(name)) for name in graph}

    # States of the discrete nodes
    states, softmax = {}, []
    for name, param in params.items():
        if isinstance(param, TabularCPD):
            if param.variable != name:
                raise ValueError('[bnlearn] >The TabularCPD of node [%s] is for variable [%s].' % (name, param.variable))
            states[name] = list(param.state_names[name])
        elif not isinstance(param, dict) or len(param) == 0:
            raise ValueError('[bnlearn] >The parameters of node [%s] must be a TabularCPD or a dict.' % (name))
        else:
            first = param if 'intercept' in param else next(iter(param.values()))
            if isinstance(first, dict) and isinstance(first.get('intercept'), dict):
                states[name] = list(first['intercept'])
                softmax.append(name)

    continuous_cpds, softmax_cpds, tables = [], [], []
    for name, param in params.items():
        if isinstance(param, TabularCPD):
            _check_table(param, parents[name], states)
            tables.append(param)
            continue
        local = {'variable': name, 'parents': parents[name],
                 'disc_parents': [p for p in parents[name] if p in states],
                 'cont_parents': [p for p in parents[name] if p not in states]}
        convert = _regression
        if name in softmax:
            if not local['cont_parents']:
                raise ValueError('[bnlearn] >Discrete node [%s] has no continuous parents: use a TabularCPD.' % (name))
            local['states'] = states[name]
            convert = _softmax
        local['configs'] = {key: convert(local, config) for key, config in _configurations(local, param, states).items()}
        (softmax_cpds if name in softmax else continuous_cpds).append(local)

    out = {'independence_test': None, 'structure_scores': None}
    if len(states) == 0:
        method = 'linear-gaussian'
        model = LinearGaussianBayesianNetwork(edges)
        model.add_nodes_from(nodes)
        for local in continuous_cpds:
            config = local['configs'][()]
            model.add_cpds(LinearGaussianCPD(local['variable'], config['beta'], config['std'], local['cont_parents']))
        continuous_cpds = None
    else:
        # The discrete part of the network. The nodes with continuous parents have no table.
        method = 'cg'
        model = DiscreteBayesianNetwork([(u, v) for u, v in edges if u in states and v in states])
        model.add_nodes_from(states)
        model.add_cpds(*tables)
        if softmax_cpds: out['softmax_cpds'] = softmax_cpds
    logger.info('Parameters are set by hand for %d nodes [%s].' % (len(params), method))

    out['model'] = model
    out['adjmat'] = bn.dag2adjmat(graph)
    out['methodtype'] = method
    out['config'] = {'method': method}
    out['continuous_cpds'] = continuous_cpds
    out['model_edges'] = list(graph.edges)
    return out


def _check_table(cpd, parents, states):
    """Check that the table fits with the edges and with the states of the parents."""
    name = cpd.variable
    if set(cpd.variables[1:]) != set(parents):
        raise ValueError('[bnlearn] >The TabularCPD of node [%s] has parents %s, but the edges give %s.' % (name, cpd.variables[1:], parents))
    for parent in parents:
        if parent not in states:
            raise ValueError('[bnlearn] >Discrete node [%s] has the continuous parent [%s]: use {"intercept": {state: value}, "coef": {parent: {state: value}}}.' % (name, parent))
        # The order matters too, because pgmpy reads the columns by position
        if list(cpd.state_names[parent]) != states[parent]:
            raise ValueError('[bnlearn] >The TabularCPD of node [%s] has states %s for parent [%s], but this node has states %s.' % (name, cpd.state_names[parent], parent, states[parent]))
    if not np.allclose(cpd.get_values().sum(axis=0), 1):
        raise ValueError('[bnlearn] >The probabilities of node [%s] do not sum to 1.' % (name))


def _configurations(local, param, states):
    """Return the parameters for each combination of states of the discrete parents: {(state, ..): dict}."""
    name, disc_parents = local['variable'], local['disc_parents']
    if not disc_parents:
        if 'intercept' not in param:
            raise ValueError('[bnlearn] >The parameters of node [%s] need an "intercept".' % (name))
        return {(): param}
    if 'intercept' in param:
        raise ValueError('[bnlearn] >Node [%s] has discrete parents %s: give the parameters for each combination of states.' % (name, disc_parents))
    configs = {key if isinstance(key, tuple) else (key,): config for key, config in param.items()}
    expected = set(itertools.product(*(states[p] for p in disc_parents)))
    if set(configs) != expected:
        raise ValueError('[bnlearn] >Node [%s] needs parameters for each combination of states of %s. Missing: %s. Unknown: %s.' % (name, disc_parents, sorted(expected - set(configs), key=str), sorted(set(configs) - expected, key=str)))
    return configs


def _coefficients(local, config, keys):
    """Check the keys, and return the coefficients in the order of the continuous parents."""
    name = local['variable']
    if not isinstance(config, dict) or set(config) - {'coef'} != keys:
        raise ValueError('[bnlearn] >The parameters of node [%s] must be a dict with the keys %s, and "coef" if there are continuous parents.' % (name, sorted(keys)))
    coef = config.get('coef', {})
    if set(coef) != set(local['cont_parents']):
        raise ValueError('[bnlearn] >Node [%s] needs one coefficient for each of the continuous parents %s, but got %s.' % (name, local['cont_parents'], list(coef)))
    return [coef[p] for p in local['cont_parents']]


def _regression(local, config):
    coef = _coefficients(local, config, {'intercept', 'std'})
    if not config['std'] > 0:
        raise ValueError('[bnlearn] >The std of node [%s] must be larger than 0.' % (local['variable']))
    # n is the number of rows in the training data: there is no doubt about these parameters
    return {'beta': [float(config['intercept']), *map(float, coef)], 'std': float(config['std']), 'n': np.inf}


def _softmax(local, config):
    coef = _coefficients(local, config, {'intercept'})
    for part in (config['intercept'], *coef):
        if not isinstance(part, dict) or set(part) != set(local['states']):
            raise ValueError('[bnlearn] >Node [%s] needs an intercept and coefficients for each of the states %s.' % (local['variable'], local['states']))
    return {'coef': np.array([[c[state] for c in coef] for state in local['states']], dtype=float),
            'intercept': np.array([config['intercept'][state] for state in local['states']], dtype=float), 'n': np.inf}
