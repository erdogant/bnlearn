"""Hybrid (mixed discrete and continuous) Bayesian networks.

Local models
------------
* continuous node        : linear Gaussian, one regression per configuration of its discrete parents.
* discrete node, only discrete parents : tabular CPD (pgmpy).
* discrete node, with continuous parents : multinomial logistic (softmax) regression on the continuous parents,
  one regression per configuration of its discrete parents.

Inference
---------
A discrete node with continuous parents makes the posterior non-Gaussian, so there is no closed form.
Inference is therefore done with likelihood weighting (the same method as ``cpdist(method="lw")`` in the
R package bnlearn): evidence nodes are fixed and every sample is weighted by the likelihood of the evidence.
"""
# ------------------------------------
# Name        : hybrid.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import logging
logger = logging.getLogger("bnlearn")

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import norm

# Weak L2 penalty on standardized features: close to maximum likelihood, but finite for separable data.
_SOFTMAX_C = 1e4
# Logit of a class that never occurs in a configuration (probability ~1e-13).
_ABSENT_LOGIT = -30.0


# %% Fit softmax local model
def fit_softmax_node(variable, parents, df, discrete_cols, continuous_cols):
    """Fit P(variable | continuous parents, discrete parents) with a softmax regression.

    One multinomial logistic regression is fitted per configuration of the discrete parents.
    Coefficients are stored on the original (not standardized) scale of the continuous parents.

    Returns
    -------
    dict with keys: 'variable', 'parents', 'disc_parents', 'cont_parents', 'states' and
    'configs': {config: {'coef': (n_states, n_cont_parents) array, 'intercept': (n_states,) array, 'n': int}}.
    """
    parents = list(parents)
    disc_parents = [p for p in parents if p in discrete_cols]
    cont_parents = [p for p in parents if p in continuous_cols]
    states = sorted(df[variable].dropna().unique().tolist())
    state_index = pd.Index(states)

    if len(disc_parents) == 0:
        groups = [((), df)]
    else:
        groups = df.groupby(disc_parents, dropna=False)

    configs = {}
    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)
        y = state_index.get_indexer(group[variable])
        X = group[cont_parents].to_numpy(dtype=float)
        coef, intercept = _fit_softmax_config(X, y, len(states))
        configs[key] = {'coef': coef, 'intercept': intercept, 'n': int(len(y))}

    return {'variable': variable, 'parents': parents, 'disc_parents': disc_parents,
            'cont_parents': cont_parents, 'states': states, 'configs': configs}


def _fit_softmax_config(X, y, n_states):
    """Softmax coefficients for one configuration of the discrete parents.

    Returns coef (n_states, p) and intercept (n_states,) in the scale of X.
    """
    from sklearn.linear_model import LogisticRegression

    n, p = X.shape
    counts = np.bincount(y[y >= 0], minlength=n_states)
    present = np.flatnonzero(counts > 0)
    coef = np.zeros((n_states, p))

    if len(present) < 2:
        # A single observed class: no regression can be fitted. Use smoothed class frequencies.
        intercept = np.log((counts + 1.0) / (n + n_states))
        return coef, intercept

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    clf = LogisticRegression(C=_SOFTMAX_C, max_iter=1000).fit((X - mu) / sd, y)

    coef_z = np.asarray(clf.coef_, dtype=float)
    intercept_z = np.asarray(clf.intercept_, dtype=float)
    if len(present) == 2:
        # sklearn returns a single logit for the second class; write it as a two-class softmax.
        coef_z = np.vstack([-coef_z[0], coef_z[0]]) / 2.0
        intercept_z = np.array([-intercept_z[0], intercept_z[0]]) / 2.0

    intercept = np.full(n_states, _ABSENT_LOGIT)
    coef[present] = coef_z / sd
    intercept[present] = intercept_z - coef[present] @ mu

    if not (np.all(np.isfinite(coef)) and np.all(np.isfinite(intercept))):
        raise ValueError('[bnlearn] >Softmax fit returned non-finite coefficients.')
    return coef, intercept


# %% Local distributions
def _config_rows(values, disc_parents, n):
    """Row indices per configuration of the discrete parents: {config tuple: array of row indices}."""
    if len(disc_parents) == 0:
        return {(): np.arange(n)}
    keys = pd.DataFrame({i: np.asarray(values[p]) for i, p in enumerate(disc_parents)})
    groups = keys.groupby(list(keys.columns), sort=False, dropna=False).indices
    return {(k if isinstance(k, tuple) else (k,)): idx for k, idx in groups.items()}


def _config_params(local, key):
    cfg = local['configs'].get(key)
    if cfg is None:
        raise ValueError('[bnlearn] >No parameters for [%s] at discrete parent configuration %s=%s: this configuration did not occur in the training data.'
                         % (local['variable'], local['disc_parents'], key))
    return cfg


def continuous_mean_std(local, values, n):
    """Mean and std of a continuous node for each of the n rows, given the parent values."""
    mean = np.empty(n)
    std = np.empty(n)
    for key, idx in _config_rows(values, local['disc_parents'], n).items():
        cfg = _config_params(local, key)
        beta = np.asarray(cfg['beta'], dtype=float)
        mu = np.full(len(idx), beta[0])
        for b, p in zip(beta[1:], local['cont_parents']):
            mu = mu + b * np.asarray(values[p], dtype=float)[idx]
        mean[idx] = mu
        std[idx] = cfg['std']
    return mean, std


def softmax_probs(local, values, n):
    """P(variable = state | parents) for each of the n rows: array (n, n_states)."""
    probs = np.empty((n, len(local['states'])))
    for key, idx in _config_rows(values, local['disc_parents'], n).items():
        cfg = _config_params(local, key)
        X = np.column_stack([np.asarray(values[p], dtype=float)[idx] for p in local['cont_parents']])
        logits = X @ cfg['coef'].T + cfg['intercept']
        logits -= logits.max(axis=1, keepdims=True)
        expl = np.exp(logits)
        probs[idx] = expl / expl.sum(axis=1, keepdims=True)
    return probs


def tabular_probs(cpd, values, n):
    """P(variable = state | parents) for each of the n rows from a pgmpy TabularCPD: array (n, n_states)."""
    parents = list(cpd.variables[1:])
    if len(parents) == 0:
        return np.broadcast_to(np.asarray(cpd.values, dtype=float), (n, cpd.variable_card))
    index = tuple(_state_index(cpd.state_names[p], values[p], p) for p in parents)
    return np.asarray(cpd.values, dtype=float)[(slice(None),) + index].T


def _state_index(states, value, name):
    """Position of the state(s) in the list of states. Raises for a state that does not exist."""
    if np.ndim(value) == 0:
        # Plain dict lookup, so that user input follows Python equality as in pgmpy (True == 1 == 1.0).
        try:
            return {s: i for i, s in enumerate(states)}[value]
        except (KeyError, TypeError):
            raise ValueError('[bnlearn] >[%s] is not a valid state for variable [%s]. Valid states: %s' % (value, name, list(states)))
    idx = pd.Index(states).get_indexer(value)
    if np.any(idx < 0):
        raise ValueError('[bnlearn] >Invalid state(s) for variable [%s]. Valid states: %s' % (name, list(states)))
    return idx


# %% Network description
def _build_nodes(model):
    """Describe every node of a bnlearn model dict: kind, parents, states and parameters.

    Returns (nodes, order) with nodes {name: dict} and order a topological order of the names.
    """
    cont = {c['variable']: c for c in (model.get('continuous_cpds') or [])}
    soft = {c['variable']: c for c in (model.get('softmax_cpds') or [])}
    disc_model = model.get('model')

    nodes = {}
    for name in model['adjmat'].columns.astype(str):
        if name in cont:
            nodes[name] = {'kind': 'continuous', 'local': cont[name], 'parents': list(cont[name]['parents'])}
        elif name in soft:
            nodes[name] = {'kind': 'softmax', 'local': soft[name], 'parents': list(soft[name]['parents']), 'states': list(soft[name]['states'])}
        else:
            cpd = disc_model.get_cpds(name) if (disc_model is not None and name in disc_model.nodes()) else None
            if cpd is None:
                raise ValueError('[bnlearn] >No distribution found for node [%s]. Fit the parameters first: bn.parameter_learning.fit(model, df, methodtype="cg").' % name)
            nodes[name] = {'kind': 'tabular', 'cpd': cpd, 'parents': list(cpd.variables[1:]), 'states': list(cpd.state_names[name])}

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    for name, node in nodes.items():
        graph.add_edges_from((p, name) for p in node['parents'])
    return nodes, list(nx.topological_sort(graph))


def _probs(node, values, n):
    if node['kind'] == 'softmax':
        return softmax_probs(node['local'], values, n)
    return tabular_probs(node['cpd'], values, n)


def _draw(probs, states, rng):
    """Draw one state per row from the row-wise probabilities."""
    cum = np.cumsum(probs, axis=1)
    k = (rng.random(len(probs))[:, None] > cum).sum(axis=1)
    return np.asarray(states)[np.minimum(k, len(states) - 1)]


# %% Likelihood weighting
class WeightedSamples:
    """Samples with importance weights from likelihood_weighting().

    Attributes
    ----------
    df : pd.DataFrame
        One column per node. Evidence and do nodes hold their fixed value.
    weights : np.ndarray
        Normalized weights (sum to 1).
    ess : float
        Effective sample size 1 / sum(weights^2). A low value means that the evidence is unlikely
        under the model and the estimates are noisy: increase ``n_samples``.
    states : dict
        States of every discrete node.
    """

    def __init__(self, df, logw, states):
        finite = np.isfinite(logw)
        if not finite.any():
            raise ValueError('[bnlearn] >The evidence has zero likelihood in all %d samples. It is (nearly) impossible under the model, or n_samples is too small.' % len(logw))
        w = np.zeros(len(logw))
        w[finite] = np.exp(logw[finite] - logw[finite].max())
        self.df = df
        self.logw = logw
        self.weights = w / w.sum()
        self.ess = float(1.0 / np.sum(self.weights ** 2))
        self.states = states

    def is_discrete(self, variable):
        return variable in self.states


def likelihood_weighting(model, n=10000, evidence=None, do=None, seed=None):
    """Sample a hybrid network in topological order, fixing evidence and do nodes.

    ``do`` nodes are set to a constant and ignore their parents (intervention, weight 1).
    ``evidence`` nodes are set to the observed value and every sample is weighted by the likelihood
    of that value given its sampled parents: the probability for a discrete node, the density for a
    continuous node.

    Parameters
    ----------
    model : dict
        Output of bn.parameter_learning.fit(..., methodtype='cg').
    n : int
        Number of samples.
    evidence, do : dict, optional
        {node: value}.
    seed : int, optional

    Returns
    -------
    WeightedSamples
    """
    if n <= 0:
        raise ValueError('Number of samples (n) must be 1 or larger!')
    evidence = dict(evidence or {})
    do = dict(do or {})
    nodes, order = _build_nodes(model)
    for kind, given in (('evidence', evidence), ('do', do)):
        unknown = [v for v in given if v not in nodes]
        if unknown:
            raise ValueError('[bnlearn] >%s variable(s) %s are not in the model (case sensitive!). Available nodes: %s' % (kind, unknown, sorted(nodes)))
    overlap = set(do) & set(evidence)
    if overlap:
        raise ValueError('[bnlearn] >A variable can not be in both [do] and [evidence]: %s' % overlap)

    rng = np.random.default_rng(seed)
    values = {}
    logw = np.zeros(n)
    for name in order:
        node = nodes[name]
        is_cont = node['kind'] == 'continuous'
        if name in do:
            if is_cont:
                values[name] = np.full(n, float(do[name]))
            else:
                values[name] = np.full(n, node['states'][_state_index(node['states'], do[name], name)])
        elif is_cont:
            mean, std = continuous_mean_std(node['local'], values, n)
            if name in evidence:
                x = float(evidence[name])
                values[name] = np.full(n, x)
                logw += norm.logpdf(x, loc=mean, scale=std)
            else:
                values[name] = mean + std * rng.standard_normal(n)
        else:
            probs = _probs(node, values, n)
            if name in evidence:
                k = _state_index(node['states'], evidence[name], name)
                values[name] = np.full(n, node['states'][k])
                with np.errstate(divide='ignore'):
                    logw += np.log(probs[:, k])
            else:
                values[name] = _draw(probs, node['states'], rng)

    df = pd.DataFrame({name: values[name] for name in model['adjmat'].columns.astype(str)})
    states = {name: node['states'] for name, node in nodes.items() if node['kind'] != 'continuous'}
    return WeightedSamples(df, logw, states)


# %% Counterfactuals
def counterfactual_samples(model, n=10000, evidence=None, do=None, seed=None):
    """Sample the world as it would have been under ``do``, for cases that match the evidence.

    Every sample is a complete world drawn with likelihood_weighting() given the evidence. The noise that
    produced this world is recovered per node, and the network is then computed again with ``do`` applied
    and the same noise:

    * continuous node : the noise is the standardized residual, which is known exactly.
    * discrete node   : Gumbel-max model, state = argmax(log p + g) with g independent standard Gumbel noise.
      The noise is drawn from its distribution given that the state in the sampled world was the maximum.

    Returns
    -------
    WeightedSamples with the counterfactual values and the weights of the evidence.
    """
    do = dict(do or {})
    ws = likelihood_weighting(model, n=n, evidence=evidence, seed=seed)
    nodes, order = _build_nodes(model)
    rng = np.random.default_rng(None if seed is None else [seed, 1])  # independent of the draws above
    factual = {name: ws.df[name].to_numpy() for name in order}
    values = {}
    for name in order:
        node = nodes[name]
        if node['kind'] == 'continuous':
            if name in do:
                values[name] = np.full(n, float(do[name]))
                continue
            mean, std = continuous_mean_std(node['local'], factual, n)
            noise = (factual[name] - mean) / std
            mean, std = continuous_mean_std(node['local'], values, n)
            values[name] = mean + std * noise
        else:
            states = np.asarray(node['states'])
            if name in do:
                values[name] = np.full(n, states[_state_index(node['states'], do[name], name)])
                continue
            # A zero probability gives log p = -inf. Samples with an impossible observation have weight 0.
            with np.errstate(divide='ignore', invalid='ignore'):
                logp = np.log(_probs(node, factual, n))
                observed = _state_index(node['states'], factual[name], name)
                rows = np.arange(n)
                top = rng.gumbel(size=n)  # the maximum of log p + g is standard Gumbel, whichever state has it
                noise = -np.log(np.exp(logp - top[:, None]) + np.exp(-rng.gumbel(size=logp.shape)))
                noise[rows, observed] = top - logp[rows, observed]
                values[name] = states[np.argmax(np.log(_probs(node, values, n)) + noise, axis=1)]

    df = pd.DataFrame({name: values[name] for name in ws.df.columns})
    return WeightedSamples(df, ws.logw, ws.states)


# %% Summaries of weighted samples
def weighted_table(ws, variables):
    """Joint probability table of discrete variables: (list of states per variable, flat probabilities in C order)."""
    states = [ws.states[v] for v in variables]
    shape = [len(s) for s in states]
    codes = [pd.Index(s).get_indexer(ws.df[v]) for v, s in zip(variables, states)]
    flat = np.ravel_multi_index(codes, shape)
    return states, np.bincount(flat, weights=ws.weights, minlength=int(np.prod(shape)))


def weighted_moments(ws, variables):
    """Weighted mean and standard deviation of continuous variables: (dict of means, dict of stds)."""
    means, stds = {}, {}
    for v in variables:
        x = ws.df[v].to_numpy(dtype=float)
        means[v] = float(np.sum(ws.weights * x))
        stds[v] = float(np.sqrt(np.sum(ws.weights * (x - means[v]) ** 2)))
    return means, stds


def weighted_quantiles(ws, variables, q):
    """Weighted quantiles of continuous variables: one dict {variable: value} per quantile in q."""
    out = [{} for _ in q]
    for v in variables:
        x = ws.df[v].to_numpy(dtype=float)
        order = np.argsort(x)
        pos = np.searchsorted(np.cumsum(ws.weights[order]), q)
        for res, i in zip(out, pos):
            res[v] = float(x[order[min(i, len(x) - 1)]])
    return out


def resample(ws, n, seed=None):
    """Draw n unweighted rows from the weighted samples (sampling importance resampling)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ws.weights), size=n, replace=True, p=ws.weights)
    return ws.df.iloc[idx].reset_index(drop=True)
