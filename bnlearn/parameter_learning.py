# ------------------------------------
# Name        : parameter_learning.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

"""Parameter learning.

Overview
----------
Parameter learning is the task to estimate the values of the conditional probability distributions (CPDs).
To make sense of the given data, we can start by counting how often each state of the variable occurs.
If the variable is dependent on the parents, the counts are done conditionally on the parents states,
i.e. for seperately for each parent configuration

Supported model families:
    * Discrete nodes: Maximum Likelihood Estimation, Bayesian Estimation
    * Continuous nodes (all continuous): Linear Gaussian Bayesian Network (OLS)
    * Mixed / Conditional Gaussian: discrete CPTs + configuration-specific linear Gaussians
    * Dynamic Bayesian Networks (DBN)
"""

# %% Libraries
import logging
logger = logging.getLogger("bnlearn")
from pgmpy.parameter_estimator import DiscreteBayesianEstimator, LinearGaussianMLE
from pgmpy.models import LinearGaussianBayesianNetwork, DiscreteBayesianNetwork
# from pgmpy.factors.continuous import LinearGaussianCPD
import bnlearn
from bnlearn.utils import infer_data_type, edges_and_nodes_from_adjmat, verbose_scope
from bnlearn.hybrid import fit_softmax_node
import copy
import math
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

_METHOD_ALIASES = {'mle': 'ml', 'maximum-likelihood': 'ml', 'maximum_likelihood': 'ml', 'bayesian': 'bayes'}
_METHODS = ('auto', 'ml', 'maximumlikelihood', 'bayes', 'DBN', 'linear-gaussian', 'lg', 'cg', 'conditional-gaussian')

# %% Parameter learning
def fit(model, df, methodtype='auto', scoretype='bdeu', smooth=None, cg_weight_agg='mean', min_abs_weight=None, n_jobs=-1, discrete_method='bayes', inplace=False, verbose=None):
    """Learn the parameters given the DAG and data.

    Fit overview
    -------------
    Maximum Likelihood Estimation
        A natural estimate for the CPDs is to simply use the *relative frequencies*
        with which the variable states have occurred. For example, if we observed 50
        occurrences of state 'cloudy' among 100 samples, we might estimate a 50%
        probability for that state. According to MLE, we should fill the CPDs to
        maximize P(data | model), which is achieved by using relative frequencies.

        While very straightforward, the ML estimator has the problem of *overfitting* to the data.
        If the observed data is not representative of the underlying distribution, ML estimations can be far off.
        When estimating parameters for Bayesian networks, lack of data is a frequent problem.
        Even if the total sample size is very large, the fact that state counts are done conditionally
        for each parent configuration causes fragmentation.
        If a variable has 3 parents that can each take 10 states, then state counts will
        be done separately for `10^3 = 1000` parent configurations.
        This makes MLE fragile and unstable for learning Bayesian Network parameters.
        A way to mitigate MLE's overfitting is *Bayesian Parameter Estimation*.

    Bayesian Parameter Estimation
        The Bayesian Parameter Estimator starts with already existing prior CPDs,
        that express our beliefs about the variables *before* the data was observed.
        Those "priors" are then updated, using the state counts from the observed data.

        One can think of the priors as consisting in *pseudo state counts*, that are added
        to the actual counts before normalization. Unless one wants to encode specific beliefs
        about the distributions of the variables, one commonly chooses uniform priors,
        i.e. ones that deem all states equiprobable.

        A very simple prior is the so-called *K2* prior, which simply adds `1` to the count of every single state.
        A somewhat more sensible choice of prior is *BDeu* (Bayesian Dirichlet equivalent uniform prior).
        For BDeu we need to specify an *equivalent sample size* `N` and then the pseudo-counts are
        the equivalent of having observed `N` uniform samples of each variable (and each parent configuration).

    Linear Gaussian (continuous)
        When all variables are continuous, parameters are estimated by ordinary least squares
        under a Linear Gaussian Bayesian Network (each node is a linear regression on its parents
        plus Gaussian noise).

    Conditional Gaussian (mixed)
        Discrete nodes keep tabular CPTs. Continuous nodes are linear Gaussians whose
        coefficients and residual variance may depend on the configuration of discrete parents.

    Parameters
    ----------
    model : dict
        Contains a model object with a key 'adjmat' (adjacency matrix).
    df : pd.DataFrame()
        Pandas DataFrame containing the data.
        For a Dynamic Bayesian Network, the column names are (variable, time slice), such as ('A', 0) and ('A', 1), with
        at least two time slices that start at 0. Each row is one sequence.
    methodtype : str, (default: 'bayes')
        Strategy for parameter learning.
            * 'ml', 'maximumlikelihood': Learning CPDs using Maximum Likelihood Estimators (discrete).
            * 'bayes': Bayesian Parameter Estimation (discrete).
            * 'DBN': DynamicBayesianNetwork (discrete, maximum likelihood). Always used when the model is a DBN.
            * 'linear-gaussian', 'lg': Linear Gaussian BN (all continuous).
            * 'cg', 'conditional-gaussian': Conditional Gaussian for mixed data.
            * 'auto': choose discrete / linear-gaussian / cg from data types.
    scoretype : str, (default : 'bdeu')
        Scoring / prior for discrete Bayesian estimation.
            * 'bdeu'
            * 'dirichlet'
            * 'k2'
    smooth : float (default: None)
        The smoothing value (α) for Bayesian parameter estimation. Should be Nonnegative.
    cg_weight_agg : str or None, (default: None)
        Controls how learned continuous coefficients should be written back into ``out['adjmat']``.
            * None: do not update adjacency weights (structure-only adjacency).
            * 'mean': update adjacency with learned coefficients.
              - Linear-Gaussian: parent->child slope directly from each CPD.
              - Conditional-Gaussian: per-edge signed mean across discrete parent configurations.
    min_abs_weight : str or None, (default: 1e-6)
        Very small absolute coefficients (<1e-6) are set to 0.0.
    n_jobs : int, (default: -1)
        Parallel jobs where supported.
    discrete_method : str, (default: 'bayes')
        Estimator of the discrete nodes when methodtype is 'cg' (mixed data): 'bayes' or 'ml' (maximum likelihood,
        no prior). The Bayesian estimator with the default prior pulls thin tables toward uniform, see ``scoretype``
        and ``smooth``.
    inplace : bool, (default: False)
        False: the tables are fitted on a copy, so the model that is passed in keeps its own tables and can be fitted again with another estimator. 
        True: the tables are stored in the model that was passed in.
    verbose : None, int or str, (default: None)
        Messages of this call only. None follows the global level of bn.set_logger(). 0 or 'silent' prints nothing,
        3 or 'info' prints the fitted tables.

    Returns
    -------
    dict with model.
        For linear-gaussian: model is a LinearGaussianBayesianNetwork.
        For cg: model is the discrete DiscreteBayesianNetwork (or None); continuous_cpds holds CG locals.
        Also includes data_type, discrete_cols, continuous_cols.

    Examples
    --------
    >>> import bnlearn as bn
    >>>
    >>> df = bn.fetch(as_dataframe=True)
    >>> model = bn.fetch('sprinkler', with_cpt=False)
    >>>
    >>> # Parameter learning
    >>> model_update = bn.parameter_learning.fit(model, df)
    >>> bn.plot(model_update)
    >>>
    >>> # Continuous data
    >>> # model_lg = bn.parameter_learning.fit(model, df_cont, methodtype='linear-gaussian')
    >>>
    >>> # Write learned continuous coefficients back into adjmat
    >>> # model_lg_w = bn.parameter_learning.fit(model, df_cont, methodtype='linear-gaussian', cg_weight_agg='mean')
    >>>
    >>> # Mixed data
    >>> # model_cg = bn.parameter_learning.fit(model, df_mixed, methodtype='cg')
    >>> # model_cg_w = bn.parameter_learning.fit(model, df_mixed, methodtype='cg', cg_weight_agg='mean')

    """
    with verbose_scope(verbose):
        return _fit(model, df, methodtype, scoretype, smooth, cg_weight_agg, min_abs_weight, n_jobs, discrete_method, inplace)


def _fit(model, df, methodtype, scoretype, smooth, cg_weight_agg, min_abs_weight, n_jobs, discrete_method, inplace):
    if methodtype not in _METHODS:
        methodtype = _METHOD_ALIASES.get(str(methodtype).lower(), methodtype)
    if methodtype not in _METHODS:
        raise ValueError("[bnlearn] >methodtype [%s] is unknown. Use one of %s." % (methodtype, list(_METHODS)))
    if discrete_method not in ('bayes', 'ml', 'maximumlikelihood'):
        raise ValueError("[bnlearn] >discrete_method [%s] is unknown. Use 'bayes' or 'ml'." % (discrete_method,))
    config = {}
    config['method'] = methodtype
    config['discrete_method'] = discrete_method
    config['n_jobs'] = n_jobs
    config['min_abs_weight'] = min_abs_weight
    config['cg_weight_agg'] = cg_weight_agg
    config['update_adjmat_with_params'] = cg_weight_agg is not None

    if cg_weight_agg not in (None, 'mean'):
        raise ValueError("[bnlearn] >cg_weight_agg must be None or 'mean'.")
    adjmat = model['adjmat']
    independence_test = model.get('independence_test', None)
    structure_config = model.get('config', {}) if isinstance(model, dict) else {}

    if (scoretype == 'dirichlet') and (smooth is None):
        raise Exception('[bnlearn] >dirichlet requires "smooth" to be not None')

    # Automatically set methodtype for DBN
    if structure_config.get('method') == 'DBN' or model.get('methodtype', {}) == 'DBN':
        config['method'] = 'DBN'
        logger.info('Methodtype is set to DynamicBayesianNetwork (DBN)')
    # Filter dataframe to adjacency variables
    if config['method'] == 'DBN':
        df = _filter_df_dbn(adjmat, df)
    else:
        df = bnlearn.filter_df(adjmat, copy.deepcopy(df))

    # Detect data types for auto / routing
    var_types = infer_data_type(df) if config['method'] != 'DBN' else {'dtype': 'discrete', 'discrete': [], 'continuous': []}
    config['data_type'] = var_types['dtype']
    config['discrete_cols'] = var_types['discrete']
    config['continuous_cols'] = var_types['continuous']

    # Resolve methodtype='auto'
    if config['method'] == 'auto':
        if config['data_type'] == 'continuous':
            config['method'] = 'linear-gaussian'
        elif config['data_type'] == 'mixed':
            config['method'] = 'cg'
        else:
            config['method'] = 'bayes'
        logger.info('methodtype="auto" -> [%s] for %s data' % (config['method'], config['data_type']))
    logger.info('Parameter learning> Computing parameters using [%s]' % (config['method']))
    # Extract underlying graph object when still a bnlearn dict
    model_obj = model['model'] if isinstance(model, dict) else model
    if not inplace and model_obj is not None:
        model_obj = copy.deepcopy(model_obj)  # keep the tables of the model that was passed in

    continuous_cpds = None
    softmax_cpds = None
    out_model = None

    # --- Discrete MLE ---
    if config['method'] in ('ml', 'maximumlikelihood'):
        if 'BayesianNetwork' not in str(type(model_obj)):
            logger.info('Converting [%s] to BayesianNetwork model.' % (str(type(model_obj))))
            model_obj = bnlearn.to_bayesiannetwork(adjmat)
        model_obj.fit(df, estimator=None)
        for cpd in model_obj.get_cpds():
            logger.info("CPD of {variable}:".format(variable=cpd.variable))
            logger.info(cpd)
        out_model = model_obj

    # --- Discrete Bayesian ---
    elif config['method'] == 'bayes':
        if 'BayesianNetwork' not in str(type(model_obj)):
            logger.info('Converting [%s] to BayesianNetwork model.' % (str(type(model_obj))))
            model_obj = bnlearn.to_bayesiannetwork(adjmat)
        estimator = DiscreteBayesianEstimator(
            prior_type=scoretype,
            equivalent_sample_size=1000,
            pseudo_counts=smooth,
            n_jobs=config['n_jobs'],
        )
        model_obj.fit(df, estimator=estimator)
        for cpd in model_obj.get_cpds():
            logger.info("CPD of {variable}:".format(variable=cpd.variable))
            logger.info(cpd)
        out_model = model_obj

    # --- Dynamic BN ---
    elif config['method'] == 'DBN':
        # pgmpy adds the learned tables after the existing ones and then uses the first, so remove the existing tables.
        model_obj.cpds = []
        model_obj.fit(df, estimator='MLE')
        for cpd in model_obj.get_cpds():
            logger.info("CPD of {variable}:".format(variable=cpd.variable))
            logger.info(cpd)
        out_model = model_obj

    # --- Pure continuous: Linear Gaussian ---
    elif config['method'] in ('linear-gaussian', 'lg'):
        if config['data_type'] != 'continuous':
            logger.warning('linear-gaussian expects all-continuous data; detected %s.' % config['data_type'])
        out_model = _fit_linear_gaussian(adjmat, df)
        for cpd in out_model.get_cpds():
            # logger.info("CPD of {variable}:".format(variable=cpd.variable))
            # logger.info(cpd)
            logger.info(f"CPD [{cpd.variable}]: {cpd}")

    # --- Mixed: Conditional Gaussian ---
    elif config['method'] in ('cg', 'conditional-gaussian'):
        if config['data_type'] == 'continuous':
            logger.warning('Data are fully continuous; using linear-gaussian instead of cg.')
            config['method'] = 'linear-gaussian'
            out_model = _fit_linear_gaussian(adjmat, df)
        elif config['data_type'] == 'discrete':
            logger.warning('Data are fully discrete; using bayes instead of cg.')
            config['method'] = 'bayes'
            if 'BayesianNetwork' not in str(type(model_obj)):
                model_obj = bnlearn.to_bayesiannetwork(adjmat)
            estimator = DiscreteBayesianEstimator(
                prior_type=scoretype,
                equivalent_sample_size=1000,
                pseudo_counts=smooth,
                n_jobs=config['n_jobs'],
            )
            model_obj.fit(df, estimator=estimator)
            out_model = model_obj
        else:
            disc_method = config['discrete_method']
            out_model, continuous_cpds, softmax_cpds = _fit_conditional_gaussian(
                adjmat, df,
                discrete_cols=config['discrete_cols'],
                continuous_cols=config['continuous_cols'],
                method_discrete=disc_method,
                scoretype=scoretype,
                smooth=smooth,
                n_jobs=config['n_jobs'],
            )

    else:
        raise ValueError("[bnlearn] >methodtype [%s] is unknown. Use one of %s." % (config['method'], list(_METHODS)))

    if config['method'] != 'DBN':
        _warn_parameters(adjmat, df, _discrete_nodes(config['method'], config['discrete_cols'], df))

    # Optionally update adjacency with learned continuous coefficients
    adjmat_out = adjmat
    if config.get('update_adjmat_with_params', False):
        if out_model is not None and config['method'] in ('linear-gaussian', 'lg'):
            adjmat_out = _adjmat_from_linear_gaussian_cpds(adjmat, out_model, min_abs_weight=min_abs_weight)
        elif continuous_cpds is not None and config['method'] in ('cg', 'conditional-gaussian'):
            adjmat_out = _adjmat_from_cg_cpds(adjmat, continuous_cpds, agg=config.get('cg_weight_agg', 'mean'), min_abs_weight=min_abs_weight)

    out = {}
    out['model'] = out_model
    out['adjmat'] = adjmat_out
    out['config'] = config
    out['independence_test'] = independence_test
    out['continuous_cpds'] = continuous_cpds  # CG local params when method is cg
    if softmax_cpds is not None:
        out['softmax_cpds'] = softmax_cpds  # softmax params of discrete nodes with continuous parents (cg only)

    # For CG the stored model is only the discrete sub-network, so its edges are
    # incomplete (often empty). The full mixed structure lives in the adjmat, so
    # always take the edges from there for CG. Otherwise downstream functions
    # (independence_test, plot, structure_scores) lose all edges between/to the
    # continuous nodes.
    if config.get('update_adjmat_with_params', False):
        # Keep edge list aligned with weighted adjacency (zeroed coefficients are dropped).
        edges, _ = edges_and_nodes_from_adjmat(adjmat_out)
        out['model_edges'] = edges
    elif continuous_cpds is not None or config['method'] in ('cg', 'conditional-gaussian'):
        edges, _ = edges_and_nodes_from_adjmat(adjmat_out)
        out['model_edges'] = edges
    elif out_model is not None and hasattr(out_model, 'edges'):
        out['model_edges'] = list(out_model.edges())
    else:
        edges, _ = edges_and_nodes_from_adjmat(adjmat_out)
        out['model_edges'] = edges

    # structure_scores expects a discrete-style model for some scorers; skip on pure LG/CG failures
    try:
        out['structure_scores'] = bnlearn.structure_scores(out, df)
    except Exception:
        out['structure_scores'] = None
        logger.debug('structure_scores not available for this model type.')
    return out


def _filter_df_dbn(adjmat, df):
    """Keep the (variable, time slice) columns of the variables in the Dynamic Bayesian Network."""
    variables = {node[0] for node in adjmat.columns}
    df = df[[col for col in df.columns if isinstance(col, tuple) and len(col) == 2 and col[0] in variables]]
    if not any(col[1] > 0 for col in df.columns):
        raise ValueError("[bnlearn] >A Dynamic Bayesian Network is learned from at least two time slices. Create the model with "
                         "bn.make_DAG(edges, methodtype='DBN') and name the columns of the dataframe (variable, time slice), "
                         "such as ('A', 0), ('B', 0), ('A', 1), ('B', 1). Each row is one sequence.")
    return df


# %% Parameters that the data can not support
def check_parameters(model, df):
    """Check whether the data contains enough information for the parameters of each node.

    Description
    -----------
    Parameter learning always returns a complete model, also if there is no data for a part of it. A probability table
    then contains equal probabilities or only the prior, and a regression has coefficients that are one of many
    possible solutions. This function finds these nodes, with the structure of the model and the data.

    The parameters of each node are learned for every combination of the states of its discrete parents (configuration).
    Rows with a missing value in the node or its parents are not used.

    Parameters
    ----------
    model : dict
        Output of bn.structure_learning.fit(), bn.make_DAG() or bn.parameter_learning.fit().
    df : pd.DataFrame
        Data to learn the parameters.

    Returns
    -------
    pd.DataFrame with one row per node:
        'node' : Name of the node.
        'configurations' : Number of combinations of the states of the discrete parents. 1 without discrete parents.
        'min_rows' : Number of rows for the configuration with the fewest rows.
        'unobserved' : Number of configurations without any rows.
        'not_unique' : Number of configurations with rows, but not enough (different) rows to determine the
            coefficients of the continuous parents. This also happens if a parent is a linear combination of others.
        'singular' : Number of configurations with rows in which the node does not vary: a probability of 0 or 1, or
            a residual standard deviation of 0. This can be correct for a node that is determined by its parents.
        'identifiable' : True if all parameters can be determined: unobserved and not_unique are both 0.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('asia', as_dataframe=True, n=100)
    >>> model = bn.make_DAG([('smoke', 'lung'), ('asia', 'dysp'), ('lung', 'dysp'), ('bronc', 'dysp')])
    >>> out = bn.check_parameters(model, df)
    >>> print(out[~out['identifiable']])

    """
    config = model.get('config') or {}
    if config.get('method') == 'DBN':
        raise ValueError('[bnlearn] >check_parameters does not support Dynamic Bayesian Networks.')
    adjmat = model['adjmat']
    missing = [node for node in adjmat.columns if node not in df.columns]
    if missing:
        raise ValueError('[bnlearn] >Variables of the model are missing in the dataframe: %s' % (missing))
    df = df[list(adjmat.columns)]
    return _check_parameters(adjmat, df, _discrete_nodes(config.get('method'), infer_data_type(df)['discrete'], df))


def _discrete_nodes(method, discrete_cols, df):
    """Nodes with a probability table. The discrete methods make a table for every node, whatever the data type."""
    if method in ('ml', 'maximumlikelihood', 'bayes'): return list(df.columns)
    if method in ('linear-gaussian', 'lg'): return []
    return discrete_cols


def _check_parameters(adjmat, df, discrete_cols):
    edges, nodes = edges_and_nodes_from_adjmat(adjmat)
    out = []
    for node in nodes:
        parents = [i for i, j in edges if j == node]
        disc_parents = [p for p in parents if p in discrete_cols]
        cont_parents = [p for p in parents if p not in discrete_cols]
        # Python integers do not overflow
        n_config = math.prod(int(df[p].nunique()) for p in disc_parents)
        data = df[[node] + parents].dropna()
        groups = [group for _, group in data.groupby(disc_parents, observed=True)] if disc_parents else [data] * (len(data) > 0)

        not_unique, singular = 0, 0
        for group in groups:
            X = _scaled(group[cont_parents])
            not_unique += len(cont_parents) > 0 and np.linalg.matrix_rank(X) < len(cont_parents)
            if node in discrete_cols:
                singular += group[node].nunique() == 1
            else:
                y = _scaled(group[[node]])
                singular += np.linalg.norm(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) <= 1e-8 * np.sqrt(len(y))
        unobserved = n_config - len(groups)
        out.append({'node': node, 'configurations': n_config, 'min_rows': 0 if unobserved > 0 else min(map(len, groups)),
                    'unobserved': unobserved, 'not_unique': int(not_unique), 'singular': int(singular),
                    'identifiable': unobserved == 0 and not_unique == 0})
    return pd.DataFrame(out)


def _scaled(df):
    """Center and scale the columns. A constant column becomes zero."""
    X = df.to_numpy(dtype=float)
    center, sd = X.mean(axis=0), X.std(axis=0)
    constant = sd <= 1e-12 * np.abs(center)
    return np.where(constant, 0.0, (X - center) / np.where(constant, 1.0, sd))


def _warn_parameters(adjmat, df, discrete_cols):
    """Warn if parameters are learned that the data can not support."""
    if not logger.isEnabledFor(logging.WARNING): return
    out = _check_parameters(adjmat, df, discrete_cols)
    out = out[~out['identifiable']]
    if len(out) == 0: return
    problems = ['%s (%d of %d)' % (row.node, row.unobserved + row.not_unique, row.configurations) for row in out.itertuples()]
    more = ', and %d more' % (len(problems) - 5) if len(problems) > 5 else ''
    logger.warning('The data does not contain enough information for all parameters of %d of %d nodes. Number of parent configurations without '
                   'enough data: %s%s. See bn.check_parameters(model, df).' % (len(out), len(adjmat.columns), ', '.join(problems[:5]), more))


# %% Linear-Gaussian parameter learning (pure continuous)
def _fit_linear_gaussian(adjmat, df):
    """Fit a LinearGaussianBayesianNetwork on continuous data."""
    edges, nodes = edges_and_nodes_from_adjmat(adjmat)
    logger.info('Fitting LinearGaussianBayesianNetwork (%d nodes, %d edges)' % (len(nodes), len(edges)))
    model = LinearGaussianBayesianNetwork(edges)
    model.add_nodes_from(nodes)
    # Ensure numeric continuous data
    df_num = df[nodes].apply(pd.to_numeric, errors='coerce')
    if not np.all(np.isfinite(df_num.to_numpy(dtype=float, copy=False))):
        raise ValueError('[bnlearn] >Linear-Gaussian parameter learning requires finite numeric values.')

    model.fit(df_num, estimator=LinearGaussianMLE())
    _validate_linear_gaussian(model)
    return model


def _validate_linear_gaussian(model):
    """Check LinearGaussianBayesianNetwork parameter consistency."""
    try:
        ok = model.check_model()
        if ok:
            logger.info('Linear-Gaussian model check: OK')
    except Exception as err:
        raise ValueError('[bnlearn] >Linear-Gaussian model validation failed: %s' % err)

    for cpd in model.get_cpds():
        std = getattr(cpd, 'std', None)
        if std is not None and (not np.isfinite(std) or std <= 0):
            raise ValueError('[bnlearn] >Invalid residual std for node %s: %s' % (cpd.variable, std))
        beta = getattr(cpd, 'beta', None)
        evidence = list(getattr(cpd, 'evidence', []) or [])
        if beta is not None and len(beta) != len(evidence) + 1:
            raise ValueError(
                '[bnlearn] >beta length mismatch for node %s: expected %d (intercept + parents), got %d'
                % (cpd.variable, len(evidence) + 1, len(beta))
            )
    return True


def _adjmat_from_linear_gaussian_cpds(base_adjmat, lg_model, min_abs_weight=1e-6):
    """Create weighted adjacency from Linear-Gaussian CPDs.

    Weights are the learned regression coefficients from parent -> child.
    Intercepts are not represented in adjacency.
    """
    adjmat_w = pd.DataFrame(0.0, index=base_adjmat.index, columns=base_adjmat.columns)

    for cpd in lg_model.get_cpds():
        child = cpd.variable
        parents = list(getattr(cpd, 'evidence', []) or [])
        beta_raw = getattr(cpd, 'beta', None)
        beta = [] if beta_raw is None else list(np.asarray(beta_raw, dtype=float).ravel())

        # beta[0] is intercept; parent coefficients start at beta[1]
        for i, parent in enumerate(parents):
            if i + 1 < len(beta) and parent in adjmat_w.index and child in adjmat_w.columns:
                w = float(beta[i + 1])
                if min_abs_weight is None:
                    adjmat_w.loc[parent, child] = w
                else:
                    adjmat_w.loc[parent, child] = 0.0 if abs(w) < min_abs_weight else w

    return adjmat_w


def _adjmat_from_cg_cpds(base_adjmat, continuous_cpds, agg='mean', min_abs_weight=1e-6):
    """Create weighted adjacency from Conditional-Gaussian local CPDs.

    Only continuous-parent -> continuous-child edges are weighted.
    For each edge, configuration-specific coefficients are aggregated.
    """
    if agg != 'mean':
        raise ValueError("[bnlearn] >Unsupported cg aggregation: %s" % agg)

    # Keep the original structure for non-CG edges.
    adjmat_w = base_adjmat.astype(float).copy()

    for local in continuous_cpds or []:
        child = local.get('variable')
        cont_parents = list(local.get('cont_parents', []) or [])
        configs = local.get('configs', {}) or {}

        for i, parent in enumerate(cont_parents):
            coeffs = []
            beta_idx = i + 1  # beta[0] is intercept
            for cfg in configs.values():
                beta_raw = cfg.get('beta', None)
                beta = [] if beta_raw is None else list(np.asarray(beta_raw, dtype=float).ravel())
                if beta_idx < len(beta):
                    coeffs.append(float(beta[beta_idx]))

            if len(coeffs) > 0 and parent in adjmat_w.index and child in adjmat_w.columns:
                w = float(np.mean(coeffs))
                if min_abs_weight is None:
                    adjmat_w.loc[parent, child] = w
                else:
                    adjmat_w.loc[parent, child] = 0.0 if abs(w) < min_abs_weight else w

    return adjmat_w


# %% Conditional-Gaussian style local fits (mixed data)
def _fit_cg_continuous_node(variable, parents, df, discrete_cols, continuous_cols, variance_floor=1e-12):
    """Fit CG local parameters for one continuous node.

    Continuous parents enter as linear regressors.
    Discrete parents define configurations; one regression (and residual std) per configuration.
    """
    parents = list(parents)
    disc_parents = [p for p in parents if p in discrete_cols]
    cont_parents = [p for p in parents if p in continuous_cols]

    y_all = df[variable].to_numpy(dtype=float, copy=False)
    n = len(y_all)

    if len(disc_parents) == 0:
        # Single linear Gaussian (same as pure continuous local CPD)
        if len(cont_parents) == 0:
            mu = float(np.mean(y_all))
            rss = float(np.sum((y_all - mu) ** 2))
            std = max(np.sqrt(rss / max(n, 1)), variance_floor)
            return {
                'variable': variable,
                'parents': parents,
                'disc_parents': [],
                'cont_parents': [],
                'configs': {(): {'beta': [mu], 'std': float(std), 'n': int(n)}},
            }

        X = df[cont_parents].to_numpy(dtype=float, copy=False)
        design = np.column_stack((np.ones(n, dtype=float), X))
        coef, _, _, _ = np.linalg.lstsq(design, y_all, rcond=None)
        resid = y_all - design.dot(coef)
        rss = float(np.dot(resid, resid))
        std = max(np.sqrt(rss / max(n, 1)), variance_floor)
        return {
            'variable': variable,
            'parents': parents,
            'disc_parents': [],
            'cont_parents': cont_parents,
            'configs': {(): {'beta': [float(c) for c in coef], 'std': float(std), 'n': int(n)}},
        }

    # One regression per discrete-parent configuration
    configs = {}
    grouped = df.groupby(disc_parents, dropna=False)
    for key, group in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        y = group[variable].to_numpy(dtype=float, copy=False)
        n_g = len(y)
        if n_g == 0:
            continue
        if len(cont_parents) == 0:
            mu = float(np.mean(y))
            rss = float(np.sum((y - mu) ** 2))
            std = max(np.sqrt(rss / max(n_g, 1)), variance_floor)
            configs[key] = {'beta': [mu], 'std': float(std), 'n': int(n_g)}
        else:
            X = group[cont_parents].to_numpy(dtype=float, copy=False)
            design = np.column_stack((np.ones(n_g, dtype=float), X))
            coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
            resid = y - design.dot(coef)
            rss = float(np.dot(resid, resid))
            std = max(np.sqrt(rss / max(n_g, 1)), variance_floor)
            configs[key] = {'beta': [float(c) for c in coef], 'std': float(std), 'n': int(n_g)}

    return {
        'variable': variable,
        'parents': parents,
        'disc_parents': disc_parents,
        'cont_parents': cont_parents,
        'configs': configs,
    }


def _fit_conditional_gaussian(adjmat, df, discrete_cols, continuous_cols, method_discrete='bayes', scoretype='bdeu', smooth=None, n_jobs=-1):
    """Fit mixed / Conditional Gaussian parameters.

    Discrete nodes: standard TabularCPDs on the discrete subgraph (discrete parents only).
    Discrete nodes with continuous parents: softmax regression on the continuous parents, one per
    configuration of the discrete parents (returned as softmax_cpds).
    Continuous nodes: configuration-specific linear Gaussians (CG local distributions).

    Returns
    -------
    (discrete_model, continuous_cpds, softmax_cpds)
    """
    edges, nodes = edges_and_nodes_from_adjmat(adjmat)
    parent_map = {n: [] for n in nodes}
    for u, v in edges:
        if v in parent_map:
            parent_map[v].append(u)

    # Discrete nodes with continuous parents (not standard CG): softmax regression on the continuous parents.
    softmax_cpds = []
    for node in discrete_cols:
        cont_pars = [p for p in parent_map.get(node, []) if p in continuous_cols]
        if cont_pars:
            logger.info('discrete node "%s" has continuous parents %s: fitting a softmax regression.' % (node, cont_pars))
            softmax_cpds.append(fit_softmax_node(node, parent_map[node], df, discrete_cols, continuous_cols))

    # Discrete sub-model
    disc_edges = [(u, v) for u, v in edges if u in discrete_cols and v in discrete_cols]
    discrete_model = None
    if len(discrete_cols) > 0:
        discrete_model = DiscreteBayesianNetwork(disc_edges)
        discrete_model.add_nodes_from(discrete_cols)
        df_disc = df[discrete_cols].copy()
        if method_discrete in ('ml', 'maximumlikelihood'):
            discrete_model.fit(df_disc, estimator=None)
        else:
            estimator = DiscreteBayesianEstimator(
                prior_type=scoretype,
                equivalent_sample_size=1000,
                pseudo_counts=smooth,
                n_jobs=n_jobs,
            )
            discrete_model.fit(df_disc, estimator=estimator)
        logger.info('Fitted discrete CPTs for %d nodes' % len(discrete_cols))
        for cpd in discrete_model.get_cpds():
            logger.info("CPD of {variable}:".format(variable=cpd.variable))
            logger.info(cpd)

    # Continuous / CG local parameters
    continuous_cpds = []
    for node in continuous_cols:
        parents = parent_map.get(node, [])
        local = _fit_cg_continuous_node(node, parents, df, discrete_cols, continuous_cols)
        continuous_cpds.append(local)
        n_cfg = len(local['configs'])
        logger.info('CG CPD of %s: %d configuration(s), cont_parents=%s, disc_parents=%s'
                    % (node, n_cfg, local['cont_parents'], local['disc_parents']))

    _validate_cg_parameters(continuous_cpds)

    return discrete_model, continuous_cpds, softmax_cpds


def _validate_cg_parameters(continuous_cpds):
    """Validate CG local continuous parameters."""
    for local in continuous_cpds:
        var = local['variable']
        n_beta_expected = len(local['cont_parents']) + 1  # intercept + continuous parents
        for key, cfg in local['configs'].items():
            beta = cfg.get('beta', [])
            std = cfg.get('std', None)
            if std is None or not np.isfinite(std) or std <= 0:
                raise ValueError('[bnlearn] >Invalid CG std for %s config %s: %s' % (var, key, std))
            if len(beta) != n_beta_expected:
                raise ValueError(
                    '[bnlearn] >CG beta length mismatch for %s config %s: expected %d, got %d'
                    % (var, key, n_beta_expected, len(beta))
                )
    logger.info('Conditional-Gaussian parameter check: OK (%d continuous nodes)' % len(continuous_cpds))
    return True
