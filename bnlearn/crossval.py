"""Cross-validation of a network, or of a structure learning method."""
# ------------------------------------
# Name        : crossval.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import logging
logger = logging.getLogger("bnlearn")

import numpy as np
import pandas as pd
from scipy.stats import norm
from tqdm import tqdm

import bnlearn as bn
from bnlearn import hybrid
from bnlearn.strength import _freeze_types
from bnlearn.utils import is_verbose, log_prefix, model_kind, verbose_scope


def cross_validate(df, model=None, loss='logl', target=None, k=10, runs=1, seed=None, params_parameter=None, **kwargs):
    """Cross-validate a network or a structure learning method.

    Description
    -----------
    The rows are divided in k folds. For each fold, the network is learned on the other folds and the loss is computed
    on the rows that were left out. The loss therefore shows how well the network describes new data.

        * With a model, only the parameters are learned again. This evaluates that network.
        * Without a model, the structure is also learned again. This evaluates the method.

    If the structure in model was learned on the same data, then its loss is too optimistic. Evaluate the
    method instead.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    model : dict, (default: None)
        Network to evaluate. None learns the structure in every fold with the parameters in kwargs.
    loss : str, (default: 'logl')
        The lower the better.
            * 'logl' : Negative log-likelihood per row. Only compare values that are computed on the same variables.
            * 'pred' : Prediction error of the target given all other variables. This is the fraction of wrong
              predictions for a discrete target, and the mean squared error for a continuous target.
    target : str, (default: None)
        Variable to predict. Required for loss='pred'.
    k : int, (default: 10)
        Number of folds.
    runs : int, (default: 1)
        Number of times that the cross-validation is repeated with other folds.
    seed : int, (default: None)
        Random seed for the folds. Use the same seed to compare networks or methods on the same folds.
    params_parameter : dict, (default: None)
        Parameters for bn.parameter_learning.fit(), such as {'methodtype': 'ml'}.
    **kwargs
        Parameters for bn.structure_learning.fit(), such as methodtype and scoretype. Only without a model.

    Returns
    -------
    dict with keys:
        'loss' : Average loss over all rows and runs.
        'folds' : Dataframe with the columns run, fold, loss, n (number of evaluated rows) and n_skipped.

    Rows are skipped if the training data has no information about their values, for example a state that does not
    occur. A warning is given in this case.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>>
    >>> # Which method describes new data best?
    >>> bn.cross_validate(df, methodtype='hc', scoretype='bic', seed=42)['loss']
    >>> bn.cross_validate(df, methodtype='nb', root_node='Wet_Grass', seed=42)['loss']
    >>>
    >>> # How well is Wet_Grass predicted with this network?
    >>> model = bn.make_DAG([('Rain', 'Wet_Grass'), ('Sprinkler', 'Wet_Grass')])
    >>> out = bn.cross_validate(df, model=model, loss='pred', target='Wet_Grass', seed=42)
    >>> print(out['loss'])
    >>> print(out['folds'])

    """
    if loss not in ('logl', 'pred'):
        raise ValueError('[bnlearn] >loss [%s] is unknown. Use "logl" or "pred".' % (loss))
    if model is not None and kwargs:
        raise ValueError('[bnlearn] >The structure is not learned if a model is given. Remove: %s' % (list(kwargs)))
    if model is not None:
        # Only the structure is used
        nodes = list(model['adjmat'].columns)
        missing = [n for n in nodes if n not in df.columns]
        if missing: raise ValueError('[bnlearn] >Variables of the model are missing in the dataframe: %s' % (missing))
        df = df[nodes]
        adjmat = pd.DataFrame(False, index=pd.Index(nodes, name='source'), columns=pd.Index(nodes, name='target'))
        for i, j in model['model_edges']: adjmat.loc[i, j] = True
    if loss == 'pred' and target not in df.columns:
        raise ValueError('[bnlearn] >loss="pred" requires a target that is a variable in the network. Got: %s' % (target))
    if not 2 <= k <= len(df):
        raise ValueError('[bnlearn] >k must be between 2 and the number of rows (%d).' % (len(df)))

    df, kwargs = _freeze_types(df, kwargs)
    rng = np.random.default_rng(seed)
    rows = []
    with tqdm(total=runs * k, desc=log_prefix(), disable=not is_verbose()) as progress:
        for run in range(runs):
            for fold, idx in enumerate(np.array_split(rng.permutation(len(df)), k)):
                train = df.drop(index=df.index[idx]) if df.index.is_unique else df.iloc[np.setdiff1d(np.arange(len(df)), idx)]
                train, test = train.reset_index(drop=True), df.iloc[idx].reset_index(drop=True)
                with verbose_scope('error'):
                    structure = {'model': None, 'adjmat': adjmat} if model is not None else bn.structure_learning.fit(train, **kwargs)
                    fitted = bn.parameter_learning.fit(structure, train, **(params_parameter or {}))
                    test = test[list(fitted['adjmat'].columns)]
                    values = -_loglik(fitted, test) if loss == 'logl' else _prediction_loss(fitted, test, target)
                used = np.isfinite(values)
                rows.append({'run': run, 'fold': fold, 'loss': values[used].mean() if used.any() else np.nan,
                             'n': int(used.sum()), 'n_skipped': int((~used).sum())})
                progress.update()

    folds = pd.DataFrame(rows)
    skipped = folds['n_skipped'].sum()
    if skipped > 0:
        logger.warning('%d of %d rows are skipped because their values do not occur (often enough) in the training data.' % (skipped, runs * len(df)))
    n = folds['n'].sum()
    return {'loss': float((folds['loss'].fillna(0) * folds['n']).sum() / n) if n > 0 else np.nan, 'folds': folds}


# %% Log-likelihood
def log_likelihood(model, df):
    """Log-likelihood of every row: how well does the network describe these rows?

    Description
    -----------
    Use rows that were not used to learn the network, because the log-likelihood of the training data increases with every edge
    that is added. Use bn.cross_validate() if there is no separate test set.

    Parameters
    ----------
    model : dict
        Model after bn.parameter_learning.fit(), for discrete, continuous or mixed data.
    df : pd.DataFrame
        Rows to evaluate. Must contain all variables of the network.

    Returns
    -------
    np.ndarray
        One value (natural logarithm) per row. The higher the better. Only compare values that are computed on the same variables.
        NaN if the network has no probability for the values in the row, for example a state that is not in the training data.
        -inf if the probability is zero.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> train, test = df.iloc[:800], df.iloc[800:]
    >>> model = bn.structure_learning.fit(train)
    >>> model = bn.parameter_learning.fit(model, train)
    >>> bn.log_likelihood(model, test).mean()

    """
    missing = [node for node in model['adjmat'].columns if node not in df.columns]
    if missing: raise ValueError('[bnlearn] >Variables of the model are missing in the dataframe: %s' % (missing))
    return _loglik(model, df)


def _loglik(model, df):
    """Log-likelihood of every row. NaN if the network has no probability for the values in the row."""
    if model_kind(model) == 'linear-gaussian':
        total = np.zeros(len(df))
        for node, (intercept, coefs, std) in bn.inference._linear_gaussian_nodes(model['model']).items():
            mean = intercept + sum(b * df[p].to_numpy(dtype=float) for p, b in coefs.items())
            total += norm.logpdf(df[node].to_numpy(dtype=float), mean, std)
        return total
    nodes, _ = hybrid._build_nodes(model)
    return sum(_node_loglik(name, node, df) for name, node in nodes.items())


def _node_loglik(name, node, df):
    known = np.ones(len(df), dtype=bool)
    if node['kind'] == 'tabular':
        # Every state of the variable and its parents must be known
        for variable, states in node['cpd'].state_names.items():
            known &= pd.Index(states).get_indexer(df[variable]) >= 0
    else:
        # A regression requires more rows than coefficients, for each configuration of the discrete parents
        local = node['local']
        for key, idx in hybrid._config_rows(df, local['disc_parents'], len(df)).items():
            cfg = local['configs'].get(key)
            known[idx] = cfg is not None and cfg['n'] > len(local['cont_parents']) + 1
        if node['kind'] == 'softmax':
            known &= pd.Index(node['states']).get_indexer(df[name]) >= 0

    out = np.full(len(df), np.nan)
    df = df.loc[known]
    if len(df) == 0: return out
    if node['kind'] == 'continuous':
        out[known] = norm.logpdf(df[name].to_numpy(dtype=float), *hybrid.continuous_mean_std(node['local'], df, len(df)))
    else:
        probs = hybrid._probs(node, df, len(df))
        with np.errstate(divide='ignore'):
            out[known] = np.log(probs[np.arange(len(df)), pd.Index(node['states']).get_indexer(df[name])])
    return out


# %% Prediction
def _prediction_loss(model, df, target):
    """Error (0 or 1) of every row for a discrete target, or the squared error for a continuous target."""
    if model_kind(model) == 'linear-gaussian' or any(c['variable'] == target for c in model.get('continuous_cpds') or []):
        out = np.full(len(df), np.nan)
        known = np.isfinite(_loglik(model, df))
        if known.any():
            predicted = bn.predict(model, df.loc[known].reset_index(drop=True), variables=target, seed=0)[target]
            out[known] = (df.loc[known, target].to_numpy(dtype=float) - predicted.to_numpy(dtype=float)) ** 2
        return out
    # P(target | all others) is proportional to the joint probability: take the state for which it is the highest.
    states = hybrid._build_nodes(model)[0][target]['states']
    joint = np.column_stack([_loglik(model, df.assign(**{target: pd.Series([state] * len(df), dtype=df[target].dtype)})) for state in states])
    out = (np.asarray(states)[np.argmax(np.nan_to_num(joint, nan=-np.inf), axis=1)] != df[target].to_numpy()).astype(float)
    out[np.isnan(joint).all(axis=1)] = np.nan
    return out
