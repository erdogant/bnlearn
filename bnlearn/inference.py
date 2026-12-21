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
import numpy as np
import pandas as pd
import bnlearn
import warnings
from bnlearn.utils import model_kind, verbose_scope, is_verbose
from bnlearn.hybrid import likelihood_weighting, weighted_table, weighted_moments

warnings.filterwarnings("ignore")

# Likelihood weighting: warn when the effective sample size drops below this value.
_MIN_ESS = 100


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
    """Container for continuous (and CG continuous) query results."""

    def __init__(self, means, variables, evidence=None, do=None, variances=None):
        self.means = means
        self.variances = variances
        self.variables = list(variables)
        self.evidence = evidence or {}
        self.do = do or {}
        self.df = None
        self.text = None

    def __repr__(self):
        parts = ['%s: mean=%.4f' % (k, v) for k, v in self.means.items()]
        return 'ContinuousQueryResult(%s)' % ', '.join(parts)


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
    """
    with verbose_scope(verbose):
        return _fit_continuous(model, variables, evidence, do, to_df, plot, elimination_order, joint, groupby, n_samples, seed)


def _fit_continuous(model, variables, evidence, do, to_df, plot, elimination_order, joint, groupby, n_samples, seed):
    if not isinstance(model, dict):
        raise Exception('[bnlearn] >Error: Input requires a object that contains the key: model.')
    if variables is None:
        raise Exception('[bnlearn] >Error: [variables] must be provided.')
    if isinstance(variables, str):
        variables = [variables]

    adjmat = model.get('adjmat')
    if adjmat is not None:
        cols = list(adjmat.columns.astype(str))
        if not np.all(np.isin(variables, cols)):
            raise Exception('[bnlearn] >Error: [variables] should match names in the model (Case sensitive!)')
        if evidence is not None and not np.all(np.isin([*evidence.keys()], cols)):
            raise Exception('[bnlearn] >Error: [evidence] should match names in the model (Case sensitive!)')
        if do is not None and not np.all(np.isin([*do.keys()], cols)):
            raise Exception('[bnlearn] >Error: [do] should match names in the model (Case sensitive!)')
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


def _linear_gaussian_means(lg, variables, evidence, do):
    """Conditional means of a LinearGaussianBayesianNetwork under do(...) and evidence.

    The do-operator is applied to the model before conditioning: every node in ``do`` loses its incoming
    edges and is fixed to the given value (mean = value, variance = 0). Evidence is then handled by ordinary
    Gaussian conditioning on the mutilated model. Observing a variable and setting it therefore differ for
    its ancestors: the mean of an ancestor is unchanged by do, but shifts under evidence.
    """
    import networkx as nx
    order = list(nx.topological_sort(lg))
    idx = {v: i for i, v in enumerate(order)}
    n = len(order)
    mu = np.zeros(n)
    W = np.zeros((n, n))  # every node is mu + W @ e, with e independent standard normal noise terms
    for v in order:
        i = idx[v]
        if v in do:
            mu[i] = float(do[v])
            continue  # incoming edges cut: no parents, no noise
        cpd = lg.get_cpds(v)
        beta = np.atleast_1d(np.asarray(cpd.beta, dtype=float))
        mu[i] = beta[0]
        for b, p in zip(beta[1:], list(cpd.evidence or [])):
            j = idx[p]
            mu[i] += b * mu[j]
            W[i] += b * W[j]
        W[i, i] += float(cpd.std)
    cov = W @ W.T
    obs = [v for v in evidence if v not in do]
    out = {}
    for v in variables:
        i = idx[v]
        if v in do:
            out[v] = float(do[v])
        elif not obs:
            out[v] = float(mu[i])
        else:
            o = [idx[x] for x in obs]
            x_o = np.array([float(evidence[x]) for x in obs])
            gain = cov[i, o] @ np.linalg.pinv(cov[np.ix_(o, o)])
            out[v] = float(mu[i] + gain @ (x_o - mu[o]))
    return out


def _query_linear_gaussian(model_dict, variables, evidence=None, do=None, to_df=True):
    """Conditional means for a LinearGaussianBayesianNetwork (step 7 + 8)."""
    lg = model_dict['model']
    if lg is None or not isinstance(lg, LinearGaussianBayesianNetwork):
        logger.error('Warning: linear-gaussian inference requires a LinearGaussianBayesianNetwork.')
        return None

    evidence = dict(evidence or {})
    do = dict(do or {})
    known = {**do, **evidence}

    if do:
        # do() cuts the incoming edges of the intervened nodes. It must not be merged with the evidence and
        # passed to a conditional predictor, because that conditions on the value instead of setting it.
        means = _linear_gaussian_means(lg, variables, evidence, do)
        result = ContinuousQueryResult(means=means, variables=variables, evidence=evidence, do=do)
        if to_df:
            result.df = pd.DataFrame([{'variable': k, 'mean': v} for k, v in means.items()])
            given = {**{f'do({k})': v for k, v in do.items()}, **evidence}
            lines = ['Continuous query: %s' % variables, 'Given: %s' % given]
            for k, v in means.items():
                lines.append('  %s -> mean = %.6f' % (k, v))
            result.text = '\n'.join(lines)
            logger.info(result.text)
        return result

    means = {}
    predict_vars = [v for v in variables if v not in known]
    for v in variables:
        if v in known:
            means[v] = float(known[v])

    if predict_vars:
        all_nodes = list(lg.nodes())
        row = {n: known[n] for n in all_nodes if n in known}
        if not row:
            # Without evidence or do the answer is the marginal mean of each variable, computed exactly from
            # the coefficients (earlier versions returned one simulated draw, which is not the mean).
            marginal = _linear_gaussian_means(lg, predict_vars, {}, {})
            means.update(marginal)
        else:
            evidence_df = pd.DataFrame([row])
            try:
                pred = lg.predict(evidence_df)
                if isinstance(pred, pd.DataFrame):
                    for v in predict_vars:
                        if v in pred.columns:
                            means[v] = float(pred[v].iloc[0])
                elif isinstance(pred, tuple) and len(pred) >= 2:
                    order, mean_arr = pred[0], np.atleast_2d(pred[1])
                    for i, name in enumerate(order):
                        if name in predict_vars:
                            means[name] = float(mean_arr[0, i])
                else:
                    for v in predict_vars:
                        means[v] = np.nan
            except Exception as err:
                logger.warning('Warning: Linear-Gaussian predict failed (%s); using simulate.' % err)
                samp = lg.simulate(n_samples=200, do=do or None, evidence=evidence or None, seed=0)
                for v in predict_vars:
                    if v in samp.columns:
                        means[v] = float(samp[v].mean())

    result = ContinuousQueryResult(means=means, variables=variables, evidence=evidence, do=do)
    if to_df:
        result.df = pd.DataFrame([{'variable': k, 'mean': v} for k, v in means.items()])
        given = {**{f'do({k})': v for k, v in do.items()}, **evidence}
        lines = ['Continuous query: %s' % variables, 'Given: %s' % given]
        for k, v in means.items():
            lines.append('  %s -> mean = %.6f' % (k, v))
        result.text = '\n'.join(lines)
        logger.info(result.text)
    return result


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


def _query_cg(model_dict, variables, evidence=None, do=None, to_df=True,
              elimination_order='greedy', joint=True, groupby=None, plot=False,
              n_samples=10000, seed=None):
    """Hybrid CG query: exact when possible, otherwise likelihood weighting."""
    evidence = dict(evidence or {})
    do = dict(do or {})

    continuous = {c['variable'] for c in (model_dict.get('continuous_cpds') or [])}
    discrete_only = not ((set(variables) | set(evidence) | set(do)) & continuous)
    if discrete_only and not model_dict.get('softmax_cpds') and model_dict.get('model') is not None:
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
    logger.info('Likelihood weighting with %d samples. Effective sample size: %.0f' % (n_samples, ws.ess))
    if ws.ess < _MIN_ESS:
        logger.warning('Warning: effective sample size is only %.0f of %d samples; the evidence is unlikely under the model. Increase n_samples.' % (ws.ess, n_samples))

    disc_query = [v for v in variables if ws.is_discrete(v)]
    cont_query = [v for v in variables if not ws.is_discrete(v)]

    disc_result = None
    if disc_query:
        disc_result = _weighted_discrete_query(ws, disc_query, evidence, do, to_df, joint, groupby, plot)

    cont_result = None
    if cont_query:
        means, stds = weighted_moments(ws, cont_query)
        cont_result = ContinuousQueryResult(means=means, variables=cont_query, evidence=evidence, do=do, variances=stds)
        cont_result.ess = ws.ess
        if to_df:
            cont_result.df = pd.DataFrame([{'variable': k, 'mean': means[k], 'std': stds[k]} for k in cont_query])
            given = {**{f'do({k})': v for k, v in do.items()}, **evidence}
            lines = ['CG continuous query: %s' % cont_query, 'Given: %s' % given]
            for k in cont_query:
                lines.append('  %s -> mean = %.6f, std = %.6f' % (k, means[k], stds[k]))
            cont_result.text = '\n'.join(lines)
            logger.info(cont_result.text)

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
