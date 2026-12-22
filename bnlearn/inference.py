"""Inference is same as asking conditional probability questions to the models."""
# ------------------------------------
# Name        : inference.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

# %% Libraries
import logging
logger = logging.getLogger("bnlearn")
import matplotlib.pyplot as plt
from pgmpy.inference import VariableElimination
from pgmpy.factors.discrete import DiscreteFactor
from pgmpy.models import LinearGaussianBayesianNetwork
from pgmpy.base import DAG
from scipy.stats import norm, multivariate_normal
import numbers
import operator
import networkx as nx
import numpy as np
import pandas as pd
import bnlearn
import warnings
from bnlearn.utils import model_kind, verbose_scope, is_verbose
from bnlearn.hybrid import (likelihood_weighting, weighted_table, weighted_moments, weighted_quantiles,
                            counterfactual_samples, _build_nodes, _config_rows, _config_params)

warnings.filterwarnings("ignore")

# Likelihood weighting: warn when the effective sample size drops below this value.
_MIN_ESS = 100
# Coverage of the interval (lower, upper) that is reported for continuous query variables.
_INTERVAL = 0.95
# Comparison operators that are allowed in the events of probability().
_OPERATORS = {'>': operator.gt, '>=': operator.ge, '<': operator.lt, '<=': operator.le}


# %% Exact inference using Variable Elimination
def fit(model,
        variables=None,
        evidence=None,
        to_df=True,
        elimination_order='greedy',
        joint=True,
        groupby=None,
        plot=False,
        do=None,
        n_samples=10000,
        seed=None,
        verbose=None,
        ):
    """Inference router: discrete Variable Elimination or continuous / CG.

    Chooses the backend from the fitted model:
        * discrete BayesianNetwork  -> :func:`fit_discrete`
        * LinearGaussianBayesianNetwork -> :func:`fit_continuous`
        * Conditional-Gaussian (mixed)  -> :func:`fit_continuous`

    Parameters match :func:`fit_discrete` and :func:`fit_continuous`.
    Evidence may contain discrete states and/or continuous numeric values when
    the model is linear-Gaussian or CG.
    ``n_samples`` and ``seed`` are used by Conditional-Gaussian models only: see :func:`fit_continuous`.
    ``verbose`` controls the printed summary and the progress messages of this call only:
    None (default) follows the global level of :func:`bnlearn.set_logger`, 0 or 'silent' prints nothing,
    3 or 'info' prints the summary, 'warning' prints warnings only.

    """
    with verbose_scope(verbose):
        return _fit(model, variables, evidence, to_df, elimination_order, joint, groupby, plot, do, n_samples, seed)


def _fit(model, variables, evidence, to_df, elimination_order, joint, groupby, plot, do, n_samples, seed):
    kind = model_kind(model)
    if kind in ('linear-gaussian', 'cg'):
        return fit_continuous(
            model,
            variables=variables,
            evidence=evidence,
            do=do,
            to_df=to_df,
            plot=plot,
            elimination_order=elimination_order,
            joint=joint,
            groupby=groupby,
            n_samples=n_samples,
            seed=seed,
        )
    return fit_discrete(
        model,
        variables=variables,
        evidence=evidence,
        to_df=to_df,
        elimination_order=elimination_order,
        joint=joint,
        groupby=groupby,
        plot=plot,
        do=do,
    )


# %% Exact inference using Variable Elimination (discrete — original behaviour)
def fit_discrete(model,
        variables=None,
        evidence=None,
        to_df=True,
        elimination_order='greedy',
        joint=True,
        groupby=None,
        plot=False,
        do=None,
        verbose=None,
        ):
    """Inference using Variable Elimination (discrete networks).

    The basic concept of variable elimination is same as doing marginalization over Joint Distribution.
    But variable elimination avoids computing the Joint Distribution by doing marginalization over much smaller factors.
    So basically if we want to eliminate X from our distribution, then we compute the product of all the factors
    involving X and marginalize over them, thus allowing us to work on much smaller factors.

    Parameters
    ----------
    model : dict
        Contains model.
    variables : List, optional
        For exact inference, P(variables | evidence). The default is None.
            * ['Name_of_node_1']
            * ['Name_of_node_1', 'Name_of_node_2']
    evidence : dict, optional
        For exact inference, P(variables | evidence). The default is None.
            * {'Rain':1}
            * {'Rain':1, 'Sprinkler':0, 'Cloudy':1}
    do : dict, optional
        Interventions for causal inference, P(variables | do(X=x), evidence).
        Whereas evidence conditions on passively observed values, do simulates
        setting the variable by intervention: incoming edges of the intervened
        variables are cut (Pearl's do-operator, comparable to mutilated() in the
        R version of bnlearn). The query runs on the mutilated network, so it
        combines freely with evidence and the other query options. The default is None.
        Example: {'Sprinkler':1}
    to_df : Bool, (default is True)
        The output is converted in the dataframe [query.df]. Enabling this function may impact the processing speed.
    elimination_order: str or list (default='greedy')
        Order in which to eliminate the variables in the algorithm. If list is provided,
        should contain all variables in the model except the ones in `variables`. str options
        are: `greedy`, `WeightedMinFill`, `MinNeighbors`, `MinWeight`, `MinFill`. Please
        refer https://pgmpy.org/exact_infer/ve.html#module-pgmpy.inference.EliminationOrder
        for details.
    joint: boolean (default: True)
        If True, returns a Joint Distribution over `variables`.
        If False, returns a dict of distributions over each of the `variables`.
    groupby: list of strings (default: None)
        The query is grouped on the variable name by taking the maximum P value for each catagory.
    plot : bool, optional
        If True, display a bar plot.
    verbose : None, int or str, (default: None)
        Messages of this call only. None follows the global level of bn.set_logger().
        0 or 'silent' hides the printed summary and the progress bar, 3 or 'info' shows them.

    Returns
    -------
    query inference object.

    Examples
    --------
    >>> import bnlearn as bn
    >>>
    >>> # Load example data
    >>> model = bn.fetch('sprinkler')
    >>> bn.plot(model)
    >>>
    >>> # Do the inference
    >>> query = bn.inference.fit(model, variables=['Wet_Grass'], evidence={'Rain':1, 'Sprinkler':0, 'Cloudy':1})
    >>> print(query)
    >>> query.df
    >>>
    >>> query = bn.inference.fit(model, variables=['Wet_Grass','Rain'], evidence={'Sprinkler':1})
    >>> print(query)
    >>> query.df
    >>>
    >>> # Causal inference: P(Wet_Grass | do(Sprinkler=1)) differs from the
    >>> # observational P(Wet_Grass | Sprinkler=1) because the intervention
    >>> # cuts the Cloudy->Sprinkler edge.
    >>> query = bn.inference.fit(model, variables=['Wet_Grass'], do={'Sprinkler':1})
    >>> query.df
    >>>

    """
    with verbose_scope(verbose):
        return _fit_discrete(model, variables, evidence, to_df, elimination_order, joint, groupby, plot, do)


def _fit_discrete(model, variables, evidence, to_df, elimination_order, joint, groupby, plot, do):
    if not isinstance(model, dict): raise Exception('[bnlearn] >Error: Input requires a object that contains the key: model.')
    adjmat = model['adjmat']
    if not np.all(np.isin(variables, adjmat.columns)):
        raise Exception('[bnlearn] >Error: [variables] should match names in the model (Case sensitive!)')
    if evidence is not None and not np.all(np.isin([*evidence.keys()], adjmat.columns)):
        raise Exception('[bnlearn] >Error: [evidence] should match names in the model (Case sensitive!)')
    if do is not None and not np.all(np.isin([*do.keys()], adjmat.columns)):
        raise Exception('[bnlearn] >Error: [do] should match names in the model (Case sensitive!)')
    if do is not None and evidence is not None and (set(do.keys()) & set(evidence.keys())):
        raise Exception('[bnlearn] >Error: A variable can not be in both [do] and [evidence]: %s' %(set(do.keys()) & set(evidence.keys())))
    logger.info('Causal inference with do-operator.' if do else '[bnlearn] >Variable Elimination.')
    # Extract model
    if isinstance(model, dict):
        model = model['model']

    # Check BayesianNetwork
    if 'BayesianNetwork' not in str(type(model)):
        logger.error('Warning: Inference requires BayesianNetwork. hint: try: parameter_learning.fit(DAG, df, methodtype="bayes") <return>')
        return None

    # Convert to BayesianNetwork
    if 'BayesianNetwork' not in str(type(model)):
        model = bnlearn.to_bayesiannetwork(adjmat)

    try:
        if do:
            # Query the mutilated network (incoming edges of the intervened nodes
            # are cut) with the interventions fixed as evidence. This is exact for
            # any mix of do and evidence, including interventions on causally
            # related nodes, where pgmpy's adjustment-based CausalInference.query
            # is not, and it keeps elimination_order/joint applicable.
            model = model.do(list(do.keys()))
        model_infer = VariableElimination(model)
    except ValueError as e:
        raise Exception(f'[bnlearn] >Error: {e}')
        # Input model does not contain learned CPDs. hint: did you run parameter_learning.fit()?

    # Computing the probability P(class | do, evidence): in the mutilated network,
    # fixing the intervened variables as evidence equals intervening on them.
    query_evidence = {**do, **(evidence or {})} if do else evidence
    query = model_infer.query(variables=variables, evidence=query_evidence, elimination_order=elimination_order, joint=joint, show_progress=logger.isEnabledFor(logging.INFO))

    # Store dataframe in query
    if isinstance(query, dict):
        # joint=False returns a dict of per-variable factors; there is no single
        # joint table to attach a dataframe or summary to. (Attaching attributes
        # to the dict raised AttributeError before, so this also unbreaks joint=False.)
        return query
    if to_df or plot:
        # Convert to Dataframe
        query.df = bnlearn.query2df(query, variables=variables, groupby=groupby)
        # Make readable text; label interventions as do(X) to keep them apart from observations
        summary_given = {**{f'do({k})': v for k, v in (do or {}).items()}, **(evidence or {})}
        query.text = summarize_inference(variables, summary_given, query, plot=plot)
        if query.text is not None and is_verbose(): print(query.text)
    else:
        query.df = None
        query.text = None

    # Return
    return query


# %% Continuous / Conditional-Gaussian inference
class ContinuousQueryResult:
    """Container for continuous (and CG continuous) query results.

    Attributes
    ----------
    means, stds : dict
        Mean and standard deviation of every query variable, given the evidence and do.
    lower, upper : dict
        Bounds of the central 95% interval of every query variable.
    df : pd.DataFrame
        The same numbers with columns variable, mean, std, lower and upper (when to_df=True).
    """

    def __init__(self, means, variables, evidence=None, do=None, variances=None, stds=None, lower=None, upper=None):
        self.means = means
        self.variances = variances
        self.stds = stds
        self.lower = lower
        self.upper = upper
        self.variables = list(variables)
        self.evidence = evidence or {}
        self.do = do or {}
        self.df = None
        self.text = None

    def __repr__(self):
        parts = ['%s: mean=%.4f, std=%.4f' % (k, v, self.stds[k]) for k, v in self.means.items()]
        return 'ContinuousQueryResult(%s)' % ', '.join(parts)


def _summarize_continuous(result, title, to_df):
    """Attach the dataframe and the readable summary to a ContinuousQueryResult."""
    if to_df:
        result.df = pd.DataFrame([{'variable': k, 'mean': result.means[k], 'std': result.stds[k], 'lower': result.lower[k], 'upper': result.upper[k]}
                                  for k in result.variables])
        given = {**{f'do({k})': v for k, v in result.do.items()}, **result.evidence}
        lines = ['%s: %s' % (title, result.variables), 'Given: %s' % given]
        for k in result.variables:
            lines.append('  %s -> mean = %.6f, std = %.6f, %.0f%% interval = [%.6f, %.6f]' % (k, result.means[k], result.stds[k], 100 * _INTERVAL, result.lower[k], result.upper[k]))
        result.text = '\n'.join(lines)
        logger.info(result.text)
    return result


def fit_continuous(model,
                   variables=None,
                   evidence=None,
                   do=None,
                   to_df=True,
                   plot=False,
                   elimination_order='greedy',
                   joint=True,
                   groupby=None,
                   n_samples=10000,
                   seed=None,
                   verbose=None,
                   ):
    """Inference for Linear-Gaussian and Conditional-Gaussian (mixed) models.

    Parameters
    ----------
    model : dict
        bnlearn model after parameter learning (linear-gaussian or cg).
    variables : list of str
        Query variables.
    evidence : dict, optional
        Observed values (discrete states and/or continuous numbers).
    do : dict, optional
        Interventions; incoming edges are treated as cut. Continuous do fixes
        the value; discrete do uses the discrete sub-model mutilation when present.
    to_df, plot
        Summary options.
    elimination_order, joint, groupby
        Used for discrete queries in CG models (groupby only with exact inference).
    n_samples : int, (default: 10000)
        CG models: number of samples for likelihood weighting.
    seed : int, optional
        CG models: random seed for likelihood weighting.
    verbose : None, int or str, (default: None)
        Messages of this call only. See :func:`fit`.

    Notes
    -----
    CG models are queried exactly with Variable Elimination when the query, the evidence and ``do`` only
    involve discrete nodes and no discrete node has continuous parents. In all other cases (continuous
    evidence, continuous parents of discrete nodes, ...) there is no closed form and likelihood weighting is
    used. The result is then approximate: the attribute ``ess`` holds the effective sample size.

    Returns
    -------
    ContinuousQueryResult, discrete query object, or dict with keys
    'discrete' / 'continuous' for mixed CG queries.
    A ContinuousQueryResult holds the mean, the standard deviation and the central 95% interval of every
    variable (``means``, ``stds``, ``lower``, ``upper``, and together in ``df``). These describe the spread of
    the variable itself under the fitted model. The uncertainty of the learned parameters is not included.
    """
    with verbose_scope(verbose):
        return _fit_continuous(model, variables, evidence, do, to_df, plot, elimination_order, joint, groupby, n_samples, seed)


def _check_names(model, variables, evidence=None, do=None):
    """Raise when a name does not occur in the model."""
    adjmat = model.get('adjmat')
    if adjmat is not None:
        cols = list(adjmat.columns.astype(str))
        for label, names in (('variables', variables), ('evidence', evidence or {}), ('do', do or {})):
            if not np.all(np.isin([*names], cols)):
                raise Exception('[bnlearn] >Error: [%s] should match names in the model (Case sensitive!)' % label)


def _fit_continuous(model, variables, evidence, do, to_df, plot, elimination_order, joint, groupby, n_samples, seed):
    if not isinstance(model, dict):
        raise Exception('[bnlearn] >Error: Input requires a object that contains the key: model.')
    if variables is None:
        raise Exception('[bnlearn] >Error: [variables] must be provided.')
    if isinstance(variables, str):
        variables = [variables]

    _check_names(model, variables, evidence, do)
    if do is not None and evidence is not None and (set(do.keys()) & set(evidence.keys())):
        raise Exception('[bnlearn] >Error: A variable can not be in both [do] and [evidence]: %s' % (set(do.keys()) & set(evidence.keys())))

    kind = model_kind(model)
    logger.info('Continuous/CG inference (%s)%s.' % (kind, ' with do-operator' if do else ''))
    if kind == 'linear-gaussian':
        return _query_linear_gaussian(model, variables=variables, evidence=evidence, do=do, to_df=to_df)

    if kind == 'cg':
        return _query_cg(
            model, variables=variables, evidence=evidence, do=do, to_df=to_df,
            elimination_order=elimination_order, joint=joint, groupby=groupby,
            plot=plot, n_samples=n_samples, seed=seed,
        )

    logger.error('Warning: fit_continuous expected a linear-gaussian or cg model; falling back to fit_discrete.')
    return fit_discrete(
        model, variables=variables, evidence=evidence, do=do, to_df=to_df,
        elimination_order=elimination_order, joint=joint, groupby=groupby, plot=plot,
    )


def _linear_gaussian_nodes(lg):
    """Parameters of a LinearGaussianBayesianNetwork in topological order: {node: (intercept, {parent: coefficient}, std)}."""
    nodes = {}
    for v in nx.topological_sort(lg):
        cpd = lg.get_cpds(v)
        beta = np.atleast_1d(np.asarray(cpd.beta, dtype=float))
        nodes[v] = (beta[0], dict(zip(list(cpd.evidence or []), beta[1:])), float(cpd.std))
    return nodes


def _gaussian_system(nodes, do=None):
    """Write every node as mu + W @ e, with e independent standard normal noise terms (one per node).

    Every node in ``do`` loses its incoming edges and its noise, and is fixed to the given value.
    Returns ({node: row}, mu, W).
    """
    do = do or {}
    idx = {v: i for i, v in enumerate(nodes)}
    mu = np.zeros(len(nodes))
    W = np.zeros((len(nodes), len(nodes)))
    for v, (intercept, coefs, std) in nodes.items():
        i = idx[v]
        if v in do:
            mu[i] = float(do[v])
            continue
        mu[i] = intercept
        for p, b in coefs.items():
            mu[i] += b * mu[idx[p]]
            W[i] += b * W[idx[p]]
        W[i, i] += std
    return idx, mu, W


def _gaussian_condition(mu_q, W_q, mu_o, W_o, x_o):
    """Mean (one row per row of x_o) and covariance of the query nodes given the observed nodes.

    Query and observed nodes are both described by the same noise terms, see _gaussian_system. They may come
    from different systems: a counterfactual query comes from the system after do, its evidence from the one before.
    """
    # Standardize the observed nodes, so that variables on very different scales do not cause rounding problems.
    scale = np.sqrt(np.sum(W_o ** 2, axis=1))
    scale[scale == 0] = 1.0
    Z_o = W_o / scale[:, None]
    gain = W_q @ Z_o.T @ np.linalg.pinv(Z_o @ Z_o.T, hermitian=True)
    mean = mu_q + ((np.atleast_2d(x_o) - mu_o) / scale) @ gain.T
    resid = W_q - gain @ Z_o
    return mean, resid @ resid.T


def _linear_gaussian_posterior(lg, variables, evidence, do, counterfactual=False):
    """Mean vector and covariance matrix of the variables in a LinearGaussianBayesianNetwork.

    By default the evidence is observed after do (P(variables | do, evidence)). With counterfactual=True the
    evidence is observed before do: it informs the noise terms, which are then kept when do is applied.
    """
    nodes = _linear_gaussian_nodes(lg)
    idx, mu, W = _gaussian_system(nodes, do)
    mu_obs, W_obs = (mu, W) if not counterfactual else _gaussian_system(nodes)[1:]
    q = [idx[v] for v in variables]
    o = [idx[v] for v in evidence]
    mean, cov = _gaussian_condition(mu[q], W[q], mu_obs[o], W_obs[o], [[float(v) for v in evidence.values()]])
    return mean[0], cov


def _query_linear_gaussian(model_dict, variables, evidence=None, do=None, to_df=True, counterfactual=False):
    """Exact mean, standard deviation and interval for a LinearGaussianBayesianNetwork."""
    lg = model_dict['model']
    if lg is None or not isinstance(lg, LinearGaussianBayesianNetwork):
        logger.error('Warning: linear-gaussian inference requires a LinearGaussianBayesianNetwork.')
        return None

    evidence = dict(evidence or {})
    do = dict(do or {})
    mean, cov = _linear_gaussian_posterior(lg, variables, evidence, do, counterfactual=counterfactual)
    means = dict(zip(variables, mean.tolist()))
    stds = dict(zip(variables, np.sqrt(np.diag(cov)).tolist()))
    z = norm.ppf(0.5 + _INTERVAL / 2)
    result = ContinuousQueryResult(means=means, variables=variables, evidence=evidence, do=do, stds=stds,
                                   lower={v: means[v] - z * stds[v] for v in variables},
                                   upper={v: means[v] + z * stds[v] for v in variables})
    return _summarize_continuous(result, 'Counterfactual query' if counterfactual else 'Continuous query', to_df)


def _weighted_factor(ws, variables):
    """Joint distribution of discrete variables from weighted samples as a pgmpy DiscreteFactor."""
    states, probs = weighted_table(ws, variables)
    return DiscreteFactor(variables, [len(s) for s in states], probs, state_names=dict(zip(variables, states)))


def _weighted_discrete_query(ws, variables, evidence, do, to_df, joint, groupby, plot):
    """Discrete query answered from weighted samples, with the same output as fit_discrete."""
    if not joint and len(variables) > 1:
        return {v: _weighted_factor(ws, [v]) for v in variables}
    query = _weighted_factor(ws, variables)
    query.ess = ws.ess
    if to_df or plot:
        query.df = bnlearn.query2df(query, variables=variables, groupby=groupby)
        given = {**{f'do({k})': v for k, v in do.items()}, **evidence}
        query.text = summarize_inference(variables, given, query, plot=plot)
        if is_verbose(): print(query.text)
    else:
        query.df = None
        query.text = None
    return query


def _is_exact_discrete(model_dict, names):
    """True when a query on these nodes can be answered with Variable Elimination on the discrete (sub-)network."""
    continuous = {c['variable'] for c in (model_dict.get('continuous_cpds') or [])}
    return not (set(names) & continuous) and not model_dict.get('softmax_cpds') and model_dict.get('model') is not None


def _query_cg(model_dict, variables, evidence=None, do=None, to_df=True,
              elimination_order='greedy', joint=True, groupby=None, plot=False,
              n_samples=10000, seed=None):
    """Hybrid CG query: exact when possible, otherwise likelihood weighting."""
    evidence = dict(evidence or {})
    do = dict(do or {})

    if _is_exact_discrete(model_dict, set(variables) | set(evidence) | set(do)):
        # Continuous nodes are never parents of discrete nodes here, so they drop out of a discrete query.
        return fit_discrete(
            model_dict,
            variables=variables,
            evidence=evidence or None,
            do=do or None,
            to_df=to_df,
            elimination_order=elimination_order,
            joint=joint,
            groupby=groupby,
            plot=plot,
        )

    ws = likelihood_weighting(model_dict, n=n_samples, evidence=evidence, do=do, seed=seed)
    _report_ess(ws, n_samples)
    return _query_weighted_samples(ws, variables, evidence, do, to_df, joint, groupby, plot, title='CG continuous query')


def _report_ess(ws, n_samples):
    logger.info('Likelihood weighting with %d samples. Effective sample size: %.0f' % (n_samples, ws.ess))
    if ws.ess < _MIN_ESS:
        logger.warning('Warning: effective sample size is only %.0f of %d samples; the evidence is unlikely under the model. Increase n_samples.' % (ws.ess, n_samples))


def _query_weighted_samples(ws, variables, evidence, do, to_df, joint, groupby, plot, title):
    """Summarize weighted samples: probability tables for discrete variables, moments and interval for continuous ones."""
    disc_query = [v for v in variables if ws.is_discrete(v)]
    cont_query = [v for v in variables if not ws.is_discrete(v)]

    disc_result = None
    if disc_query:
        disc_result = _weighted_discrete_query(ws, disc_query, evidence, do, to_df, joint, groupby, plot)

    cont_result = None
    if cont_query:
        means, stds = weighted_moments(ws, cont_query)
        lower, upper = weighted_quantiles(ws, cont_query, [0.5 - _INTERVAL / 2, 0.5 + _INTERVAL / 2])
        cont_result = ContinuousQueryResult(means=means, variables=cont_query, evidence=evidence, do=do, variances=stds, stds=stds, lower=lower, upper=upper)
        cont_result.ess = ws.ess
        _summarize_continuous(cont_result, title, to_df)

    if cont_result is None:
        return disc_result
    if disc_result is None:
        return cont_result
    return {
        'discrete': disc_result,
        'continuous': cont_result,
        'variables': variables,
        'evidence': evidence,
        'do': do,
        'ess': ws.ess,
    }


# %% Prediction of continuous variables for many rows
def _predict_gaussian(model, variables, df):
    """Exact mean and std of continuous variables for every row of df, or None when there is no closed form.

    Given all discrete nodes, a conditional Gaussian model is a linear Gaussian model. The closed form
    therefore needs every discrete node in df, and also the continuous parents of discrete nodes.
    """
    observed = list(df.columns)
    if model_kind(model) == 'linear-gaussian':
        groups = [(_linear_gaussian_nodes(model['model']), np.arange(len(df)))]
    else:
        nodes, order = _build_nodes(model)
        continuous = [v for v in order if nodes[v]['kind'] == 'continuous']
        discrete = [v for v in order if v not in continuous]
        required = set(discrete).union(*[nodes[v]['parents'] for v in discrete])
        if not set(variables) <= set(continuous) or not required <= set(observed):
            return None
        groups = []
        for key, rows in _config_rows(df, discrete, len(df)).items():
            state = dict(zip(discrete, key))
            regime = {}
            for v in continuous:
                local = nodes[v]['local']
                cfg = _config_params(local, tuple(state[p] for p in local['disc_parents']))
                regime[v] = (cfg['beta'][0], dict(zip(local['cont_parents'], cfg['beta'][1:])), cfg['std'])
            groups.append((regime, rows))

    means = np.empty((len(df), len(variables)))
    stds = np.empty((len(df), len(variables)))
    for nodes, rows in groups:
        idx, mu, W = _gaussian_system(nodes)
        names = [v for v in observed if v in idx]
        o = [idx[v] for v in names]
        q = [idx[v] for v in variables]
        x_o = df[names].iloc[rows].to_numpy(dtype=float)
        means[rows], cov = _gaussian_condition(mu[q], W[q], mu[o], W[o], x_o)
        stds[rows] = np.sqrt(np.diag(cov))
    return means, stds


# %% Probability of an event
def probability(model, event, evidence=None, do=None, n_samples=10000, seed=None, verbose=None):
    """Probability of an event or range, P(event | evidence, do).

    Works for discrete, linear-Gaussian and conditional Gaussian (mixed) models.

    Parameters
    ----------
    model : dict
        bnlearn model after parameter learning.
    event : dict
        One condition per variable. The event occurs when all conditions hold.
            * {'X': ('>', 5)}       : comparison, one of '>', '>=', '<', '<='
            * {'X': (2, 5)}         : range, 2 <= X <= 5
            * {'Rain': 1}           : state of a discrete variable
            * {'Season': ['summer', 'autumn']} : one of these states
            * {'X': ('>', 5), 'Rain': 1}       : both
    evidence : dict, optional
        Observed values, as in :func:`fit`.
    do : dict, optional
        Interventions, as in :func:`fit`.
    n_samples : int, (default: 10000)
        Mixed models: number of samples for likelihood weighting.
    seed : int, optional
        Random seed for the sampling and for the numerical integration.
    verbose : None, int or str, (default: None)
        Messages of this call only. See :func:`fit`.

    Returns
    -------
    float
        The probability of the event.

    Notes
    -----
    Discrete models are answered exactly with Variable Elimination. Linear-Gaussian models use the normal
    distribution: exact for one variable, and numerical integration for an event on several variables. Mixed models use
    likelihood weighting, unless the query only involves discrete nodes that have no continuous parents.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>> bn.inference.probability(model, event={'Wet_Grass': 1, 'Rain': 0}, evidence={'Sprinkler': 1})
    >>> # 0.63

    """
    with verbose_scope(verbose):
        return _probability(model, event, dict(evidence or {}), dict(do or {}), n_samples, seed)


def _probability(model, event, evidence, do, n_samples, seed):
    if not event:
        raise ValueError('[bnlearn] >[event] must contain at least one condition, such as {"X": (">", 5)}.')
    variables = list(event)
    _check_names(model, variables, evidence, do)
    fixed = set(event) & (set(evidence) | set(do))
    if fixed:
        raise ValueError('[bnlearn] >A variable can not be in both [event] and [evidence] or [do]: %s' % fixed)
    if set(evidence) & set(do):
        raise ValueError('[bnlearn] >A variable can not be in both [do] and [evidence]: %s' % (set(evidence) & set(do)))

    if model_kind(model) == 'linear-gaussian':
        mean, cov = _linear_gaussian_posterior(model['model'], variables, evidence, do)
        bounds = np.array([_event_bounds(v, event[v]) for v in variables])
        return _gaussian_box(mean, cov, bounds[:, 0], bounds[:, 1], seed)

    if _is_exact_discrete(model, set(variables) | set(evidence) | set(do)):
        query = fit_discrete(model, variables=variables, evidence=evidence or None, do=do or None, to_df=False)
        masks = [_event_mask(v, np.asarray(query.state_names[v]), event[v], query.state_names[v]) for v in query.variables]
        return float(query.values[np.ix_(*masks)].sum())

    ws = likelihood_weighting(model, n=n_samples, evidence=evidence, do=do, seed=seed)
    _report_ess(ws, n_samples)
    hit = np.ones(n_samples, dtype=bool)
    for v in variables:
        hit &= _event_mask(v, ws.df[v].to_numpy(), event[v], ws.states.get(v))
    return float(min(np.sum(ws.weights[hit]), 1.0))


def _event_comparisons(variable, condition):
    """Write ('>', 5) or (2, 5) as a list of (operator, value)."""
    if len(condition) == 2 and isinstance(condition[1], numbers.Real):
        low, high = condition
        if isinstance(low, str) and low in _OPERATORS:
            return [(low, high)]
        if isinstance(low, numbers.Real) and low <= high:
            return [('>=', low), ('<=', high)]
    raise ValueError("[bnlearn] >Condition %s for [%s] is not valid. Use a comparison such as ('>', 5), or a range (low, high)." % (condition, variable))


def _event_bounds(variable, condition):
    """Lower and upper bound of the condition on a continuous variable."""
    if not isinstance(condition, tuple):
        raise ValueError("[bnlearn] >[%s] is continuous, so a single value has probability 0. Use a comparison such as ('>', 5), or a range (low, high)." % variable)
    low, high = -np.inf, np.inf
    for op, value in _event_comparisons(variable, condition):
        if op in ('>', '>='):
            low = value
        else:
            high = value
    return low, high


def _event_mask(variable, values, condition, states=None):
    """Boolean array: which values satisfy the condition. ``states`` is None for a continuous variable."""
    if isinstance(condition, tuple) or states is None:
        _event_bounds(variable, condition)  # validates
        return np.all([_OPERATORS[op](values, x) for op, x in _event_comparisons(variable, condition)], axis=0)
    wanted = condition if isinstance(condition, list) else [condition]
    unknown = [x for x in wanted if x not in states]
    if unknown:
        raise ValueError('[bnlearn] >%s not valid for variable [%s]. Valid states: %s' % (unknown, variable, list(states)))
    return np.isin(values, wanted)


def _gaussian_box(mean, cov, low, high, seed):
    """P(low <= X <= high) for a multivariate normal X."""
    std = np.sqrt(np.diag(cov))
    known = std == 0
    if np.any((mean[known] < low[known]) | (mean[known] > high[known])):
        return 0.0
    if np.all(known):
        return 1.0
    std = std[~known]
    low = (low[~known] - mean[~known]) / std
    high = (high[~known] - mean[~known]) / std
    if len(std) == 1:
        # Use the smaller tail: 1 - cdf loses all digits far to the right.
        return float(norm.cdf(high[0]) - norm.cdf(low[0]) if low[0] < 0 else norm.sf(low[0]) - norm.sf(high[0]))
    corr = cov[np.ix_(~known, ~known)] / np.outer(std, std)
    p = multivariate_normal(cov=corr, allow_singular=True, seed=seed).cdf(high, lower_limit=low)
    return float(np.clip(p, 0.0, 1.0))


# %% Counterfactuals
def counterfactual(model, variables, evidence, do, to_df=True, n_samples=10000, seed=None, verbose=None):
    """Counterfactual query: given what was observed, what would have happened under do?

    ``evidence`` is what happened in reality. ``do`` is what is changed afterwards, for the same case. This differs
    from :func:`fit` with both arguments, where the evidence is observed after the intervention. The same
    variable may therefore be in both: observed X=0, but what if X had been 1?

    The computation follows Pearl's three steps:
        1. Abduction: the evidence informs the noise terms of the case (everything not explained by the parents).
        2. Action: the incoming edges of the nodes in ``do`` are cut and the nodes are set.
        3. Prediction: the network is computed again with the same noise terms.

    Parameters
    ----------
    model : dict
        bnlearn model after parameter learning (discrete, linear-gaussian or cg).
    variables : str or list of str
        Query variables.
    evidence : dict
        Observed values in the real world. Give all values that are known for the case.
    do : dict
        Values that are set in the counterfactual world.
    to_df : bool, (default: True)
        Store the results as a dataframe in .df and a summary in .text.
    n_samples : int, (default: 10000)
        Discrete and mixed models: number of samples.
    seed : int, optional
        Discrete and mixed models: random seed.
    verbose : None, int or str, (default: None)
        Messages of this call only. See :func:`fit`.

    Returns
    -------
    The same types as :func:`fit`, for the variables in the counterfactual world.

    Notes
    -----
    * The edges must be causal, and there must be no hidden common causes. A counterfactual depends more
      strongly on these assumptions than a prediction does.
    * Linear-Gaussian models are answered exactly.
    * For discrete nodes the probability tables do not determine the counterfactual: different mechanisms can
      give the same tables. The Gumbel-max model [1]_ is used, which assumes that an outcome does not
      change to another state when do made the observed state relatively more likely. For nodes with two states
      this is the usual monotonicity assumption. The results for discrete nodes are approximate (sampling).

    References
    ----------
    .. [1] Oberst, M., & Sontag, D. (2019). Counterfactual Off-Policy Evaluation with Gumbel-Max Structural
       Causal Models. ICML.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>> # The sprinkler was on and the grass was wet. Would it have been wet with the sprinkler off?
    >>> q = bn.inference.counterfactual(model, variables=['Wet_Grass'], evidence={'Sprinkler': 1, 'Wet_Grass': 1}, do={'Sprinkler': 0}, seed=0)
    >>> q.df

    """
    with verbose_scope(verbose):
        if isinstance(variables, str):
            variables = [variables]
        if not do:
            raise ValueError('[bnlearn] >[do] is required: it describes what is different in the counterfactual world.')
        evidence, do = dict(evidence or {}), dict(do)
        _check_names(model, variables, evidence, do)
        if model_kind(model) == 'linear-gaussian':
            return _query_linear_gaussian(model, variables, evidence, do, to_df, counterfactual=True)
        ws = counterfactual_samples(model, n=n_samples, evidence=evidence, do=do, seed=seed)
        _report_ess(ws, n_samples)
        return _query_weighted_samples(ws, variables, evidence, do, to_df, joint=True, groupby=None, plot=False, title='Counterfactual query')


# %% d-separation
def dsep(model, x, y, evidence=None):
    """Is x independent of y given the evidence, according to the graph (d-separation)?

    Only the edges are used, so the model does not need parameters. To test independence in data, use
    :func:`bnlearn.independence_test`.

    Parameters
    ----------
    model : dict
        bnlearn model with a directed acyclic graph.
    x, y : str
        Names of the two nodes.
    evidence : str or list of str, optional
        Names of the nodes that are observed.

    Returns
    -------
    bool
        True: x and y are d-separated, so they are independent given the evidence.
        False: there is an open path between x and y, so they can be dependent.

    Examples
    --------
    >>> import bnlearn as bn
    >>> model = bn.fetch('sprinkler')
    >>> bn.inference.dsep(model, 'Sprinkler', 'Rain')
    >>> # False: Cloudy is a common cause
    >>> bn.inference.dsep(model, 'Sprinkler', 'Rain', evidence='Cloudy')
    >>> # True
    >>> bn.inference.dsep(model, 'Sprinkler', 'Rain', evidence=['Cloudy', 'Wet_Grass'])
    >>> # False: observing the common effect Wet_Grass opens a path

    """
    evidence = [evidence] if isinstance(evidence, str) else list(evidence or [])
    adjmat = model['adjmat']
    unknown = [v for v in [x, y] + evidence if v not in adjmat.columns]
    if unknown:
        raise ValueError('[bnlearn] >%s not in the model (case sensitive!). Available nodes: %s' % (unknown, list(adjmat.columns)))
    if x == y or x in evidence or y in evidence:
        raise ValueError('[bnlearn] >[x], [y] and [evidence] must be different nodes.')
    dag = DAG()
    dag.add_nodes_from(adjmat.columns)
    # Weights can be negative (regression coefficients), so test for non-zero.
    dag.add_edges_from([(u, v) for u in adjmat.index for v in adjmat.columns if adjmat.loc[u, v] != 0])
    return not dag.is_dconnected(x, y, observed=evidence)


#%%
def summarize_inference(variables, evidence, query, plot=False):
    """
    Summarize inference results based on a Bayesian Network inference output.

    Parameters
    ----------
    variables : list of str
        Variables being queried (e.g., ['Machine failure'] or multiple).
    evidence : dict
        Evidence variables and their fixed values (e.g., {'Torque [Nm]_category': 'high'}).
    query : Object from inference.fit()
        Inference output containing the queried variables and probability 'p' in a Dataframe (query.df)
    plot : bool, optional
        If True, display a bar plot.

    Returns
    -------
    str
        A textual summary.

    """
    df = query.df

    def is_binary(series):
        return sorted(series.dropna().unique()) in [[0, 1], [1, 0]]

    lines = []
    lines.append(f"\nSummary for variables: {variables}")
    evidence_txt = f"{', '.join([f'{k}={v}' for k, v in evidence.items()])}"
    lines.append(f"Given evidence: {evidence_txt}")

    for var in variables:
        lines.append(f"\n{var} outcomes:")
        grouped = df.groupby(var)['p'].sum()
        total = grouped.sum()
        for val, prob in grouped.items():
            description = f"{var}: {val}"
            lines.append(f"- {description} ({prob/total:.1%})")

    if plot:
        # Plot dominant probabilities
        for var in variables:
            grouped = df.groupby(var)['p'].sum()
            total = grouped.sum()
            percentages = (grouped / total) * 100

            plt.figure(figsize=(8, 4))
            labels = [f'state_{x}' for x in percentages.index]
            bars = plt.barh(labels, percentages.values, color='#4a90e2', edgecolor='black')
            plt.xlabel('Percentage (%)', fontsize=12)
            plt.title(f'Inference Summary: {var}\n{evidence_txt}', fontsize=12)
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            plt.gca().invert_yaxis()

            # Add percentages at end of bars
            for bar in bars:
                width = bar.get_width()
                plt.text(width + 1.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', va='center', fontsize=10)

            plt.xlim(0, max(percentages.values)*1.1)  # Make 10% larger
            plt.tight_layout()
            plt.show()

    return "\n".join(lines)
