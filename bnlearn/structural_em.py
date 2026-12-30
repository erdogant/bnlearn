"""Learn a Bayesian network from data with missing values or hidden variables."""
# ------------------------------------
# Name        : structural_em.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import itertools
import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import bnlearn as bn
from bnlearn.strength import _freeze_types
from bnlearn.utils import infer_data_type, verbose_scope

logger = logging.getLogger(__name__)

# Number of times that the missing values are drawn again for one structure.
_PARAMETER_STEPS = 5
# Methods of bn.structure_learning.fit() that can use a prior.
_SCORE_METHODS = ('hc', 'hillclimbsearch', 'tabu', 'ex', 'exhaustivesearch', 'mmhc', 'h2pc', 'rsmax2')


def structural_em(df, hidden=None, max_iter=20, seed=None, params_parameter=None, **kwargs):
    """Learn the structure and the parameters from data with missing values or hidden variables.

    Description
    -----------
    Structure learning needs complete rows. Removing all rows with a missing value can remove most of the data, and
    imputing the values beforehand can create or hide relations between the variables. This function repeats these steps:

    1. Learn the structure on the completed data.
    2. Learn the parameters, and use this network to draw new values for the missing values, given the observed values in
       the same row. This step is repeated a few times, because the parameters and the new values depend on each other.

    It stops when the edges remain the same, or after max_iter iterations.

    A hidden variable is a variable for which nothing is observed, for example an unknown type of customer. It is
    treated as a discrete column in which all values are missing. The first values are clusters of the rows.

    Parameters
    ----------
    df : pd.DataFrame
        Data with missing values. Discrete, continuous or mixed.
    hidden : dict, optional
        Hidden variables with their number of states, for example {'customer_type': 3}.
    max_iter : int, (default: 20)
        Maximum number of iterations.
    seed : int, optional
        Random seed. The result depends on random draws, so set the seed to get the same network again.
    params_parameter : dict, optional
        Parameters for bn.parameter_learning.fit() on the final completed data.
    **kwargs :
        Parameters for bn.structure_learning.fit(), such as methodtype, scoretype and black_list.

    Returns
    -------
    dict
        Output of bn.parameter_learning.fit(), with the extra key 'structural_em':
        * 'df': The completed data, with a column for each hidden variable.
        * 'converged': True if the edges remained the same in the last two iterations.
        * 'history': DataFrame with the number of edges, and the number of edges that differ from the previous iteration.

    Notes
    -----
    The score would see every imputed value as an observation, and accept edges with too little evidence. An edge therefore
    gets a penalty that increases with the number of rows in which one of its two variables is missing. This is done with
    the parameter prior, for the methods that use a score. The penalty is not used if you set your own prior.

    The method assumes that values are missing at random: whether a value is missing can depend on the observed values,
    but not on the missing value itself.

    The states of a hidden variable have no meaning, and are numbered from 0. Its edges can only be trusted if it has a
    strong relation with several observed variables.

    References
    ----------
    * N. Friedman, The Bayesian Structural EM Algorithm, UAI 1998. Here the missing values are drawn from their
      distribution instead of computing the expected score of every network.

    Examples
    --------
    >>> import bnlearn as bn
    >>> import numpy as np
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> df = df.mask(np.random.default_rng(1).random(df.shape) < 0.2)
    >>>
    >>> model = bn.structural_em(df, seed=1)
    >>> model['structural_em']['history']
    >>> bn.plot(model)
    >>>
    >>> # Learn with a hidden variable
    >>> model = bn.structural_em(df, hidden={'H': 2}, seed=1)

    """
    if kwargs.get('scoretype') == 'bhd': raise ValueError('[bnlearn] >scoretype="bhd" is not supported in structural_em.')
    hidden = hidden or {}
    df = df.copy()
    df.columns = df.columns.astype(str)
    if set(hidden) & set(df.columns):
        raise ValueError('[bnlearn] >The hidden variables are already in the dataframe: %s' % (sorted(set(hidden) & set(df.columns))))
    if any(n < 2 for n in hidden.values()):
        raise ValueError('[bnlearn] >A hidden variable needs at least 2 states.')
    if df.isna().all().any():
        raise ValueError('[bnlearn] >No values are observed in %s. Use the parameter >hidden for hidden variables.' % (df.columns[df.isna().all()].tolist()))
    missing = df.isna()
    missing[list(hidden)] = True
    if not missing.any(axis=None):
        raise ValueError('[bnlearn] >The data has no missing values: use bn.structure_learning.fit().')

    # Start with values that are drawn from the observed values of the same column
    rng = np.random.default_rng(seed)
    full = pd.DataFrame({col: _fill(df[col], rng) for col in df.columns}, index=df.index)
    full = _add_hidden(full, hidden, seed)
    full, kwargs = _freeze_types(full, kwargs)
    if kwargs.get('prior') is None and kwargs.get('methodtype', 'hc') in _SCORE_METHODS:
        kwargs.update(prior='cs', prior_beta=_prior_missing(missing, hidden))

    history, edges, converged = [], set(), False
    for i in range(max_iter):
        with verbose_scope('error'):
            model = bn.structure_learning.fit(full, seed=seed, **kwargs)
            previous, edges = edges, set(model['model_edges'])
            history.append({'n_edges': len(edges), 'n_edges_changed': len(edges ^ previous)})
            converged = i > 0 and edges == previous
            if converged: break
            for _ in range(_PARAMETER_STEPS):
                full = _draw(full, missing, _fit_parameters(model, full), int(rng.integers(2**31)))
        logger.info('Structural EM iteration %d: %d edges, %d changed.' % (i + 1, len(edges), len(edges ^ previous)))
    if not converged:
        logger.info('Structural EM stopped after the maximum of %d iterations.' % (max_iter))

    model = bn.parameter_learning.fit(model, full, **(params_parameter or {}))
    model['structural_em'] = {'df': full, 'converged': converged, 'history': pd.DataFrame(history)}
    return model


def _fill(col, rng):
    """Replace the missing values by random observed values, with the data type as it would be without missing values."""
    gaps = col.isna().to_numpy()
    if not gaps.any(): return col
    observed = col[~gaps].infer_objects()
    # Pandas stores integers with missing values as floats
    if pd.api.types.is_numeric_dtype(observed) and not pd.api.types.is_bool_dtype(observed):
        if (observed == observed.round()).all(): observed = observed.astype(int)
    values = np.empty(len(col), dtype=object)
    values[~gaps] = observed
    values[gaps] = rng.choice(observed.to_numpy(), gaps.sum())
    return pd.Series(values, index=col.index).astype(observed.dtype)


def _prior_missing(missing, hidden):
    """Prior against edges between variables that are often missing.

    The score sees every imputed value as an observation. An edge is therefore accepted with too little evidence. The BIC
    penalty for one parameter is log(n) / 2 for n rows. If a fraction f of the rows has both values, then the evidence is
    1 / f times too large, and the penalty is increased by the same factor.
    """
    observed = ~missing.drop(columns=list(hidden))
    prior_beta = {}
    for i, j in itertools.permutations(observed.columns, 2):
        n = max((observed[i] & observed[j]).sum(), 1)
        extra = np.log(len(missing)) / 2 * (len(missing) / n - 1)
        # Gives a weight of -extra in both directions, see structure_learning._prior_weights
        prior_beta[(i, j)] = 1 / (np.exp(min(extra, 100)) + 2)
    return prior_beta


def _fit_parameters(model, full):
    """Maximum likelihood, because a prior would weaken the relations in every iteration."""
    method = 'ml' if infer_data_type(full)['dtype'] == 'discrete' else 'auto'
    return bn.parameter_learning.fit(model, full, methodtype=method, discrete_method='ml')


def _add_hidden(df, hidden, seed):
    """Add the first values of the hidden variables: clusters of the rows."""
    if not hidden: return df
    X = StandardScaler().fit_transform(pd.get_dummies(df, columns=infer_data_type(df)['discrete']).astype(float))
    df = df.copy()
    for name, n_states in hidden.items():
        kmeans = KMeans(n_clusters=n_states, n_init=10, random_state=seed).fit(X)
        df[name] = kmeans.labels_
        # The next hidden variable describes what is not explained by this one
        X = X - kmeans.cluster_centers_[kmeans.labels_]
    return df


def _draw(full, missing, model, seed):
    """Draw new values for the missing values. A value that is not possible in the model keeps its previous value."""
    new = bn.impute.network(full.mask(missing), model, seed=seed, method='sample', n_samples=200)
    return new.where(new.notna(), full).astype(full.dtypes)
