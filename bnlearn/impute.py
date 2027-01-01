"""Impute methods."""
# ------------------------------------
# Name        : impute.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from scipy.special import logsumexp
from tqdm import tqdm
import itertools
import math
import bnlearn as bn
from bnlearn import hybrid
from bnlearn.crossval import _node_loglik
from bnlearn.utils import disable_tqdm, log_prefix, model_kind
import logging
logger = logging.getLogger("bnlearn")

# Connected missing values in one row: with more combinations of states than this, bn.inference.fit is used per row.
_MAX_COMBINATIONS = 10000
# Number of rows that are computed at the same time.
_MAX_BATCH = 200000


# %% Impute
def knn_imputer(df, n_neighbors=2, weights="uniform", metric='nan_euclidean', string_columns=None, scaling=True):
    logger.warning("knn_imputer() is deprecated and will be removed in a future version > 1.2.0. Use bn.impute.knn() instead.")
    return knn(df, n_neighbors=n_neighbors, weights=weights, metric=metric, string_columns=string_columns, scaling=scaling)

def knn(df, n_neighbors=2, weights="uniform", metric='nan_euclidean', string_columns=None, scaling=True):
    """Impute missing values.

    Impute missing values in a DataFrame using KNN imputation for both numeric and categorical columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing both numeric and string columns.
    n_neighbors : int, optional
        Number of neighboring samples to use for imputation (default is 2).
    weights : str, optional
        Weight function used in prediction. Possible values:
        - 'uniform' : uniform weights. All points in each neighborhood are weighted equally.
        - 'distance' : weight points by the inverse of their distance. in this case, closer neighbors of a query point will have a greater influence than neighbors which are further away.
        - callable : a user-defined function which accepts an array of distances, and returns an array of the same shape containing the weights.
    metric : default='nan_euclidean'
        Distance metric for searching neighbors.
    string_columns : list or str, optional
        A list of column names or a single column name (string) that contains string/categorical data.
        These columns will be removed using LabelEncoder before imputation (default is None).
        ['car name', 'origin']
    scaling : bool
        True: standardize numerical variables before learning NN model to determine the missing category.
        False: Use data as is.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with imputed values. Numeric columns will have missing values filled using KNN imputation,
        and original string columns (if any) will be retained.

    Notes
    -----
    - String columns are encoded to numerical values using LabelEncoder for imputation and decoded back after the imputation process.
    - The function automatically identifies numeric columns and handles conversion to appropriate data types if necessary.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = pd.DataFrame({
    ...    'age': [25, np.nan, 27],
    ...    'income': [50000, 60000, np.nan],
    ...    'city': ['New York', np.nan, 'Los Angeles']
    ... })
    >>> bn.impute.knn(df, n_neighbors=3, weights='distance', string_columns='city')
         age   income          city
    0  25.0  50000.0      New York
    1  25.0  60000.0      New York
    2  27.0  55000.0  Los Angeles

    """
    logger.info('Start imputation using method: KNN')
    # Set columsn to categorical or float
    df, string_columns = _typing(df, string_columns)

    # Initialize the KNN imputer
    imputer = KNNImputer(n_neighbors=n_neighbors, weights=weights, metric=metric)

    # Impute only the numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputed_values = imputer.fit_transform(df[numeric_cols])

    # Create a new DataFrame for imputed numeric values
    df_imputed = pd.DataFrame(imputed_values, columns=numeric_cols, index=df.index)

    # Add the original string columns back to the imputed DataFrame if any
    if string_columns is not None:
        for col in string_columns:
            df_imputed[col] = df[col]

    # Impute categorical columns with the most frequent value
    df_imputed = _knn_catagorical(df_imputed, string_columns, numeric_cols, scaling=scaling)

    # Return
    return df_imputed


def _knn_catagorical(df, string_columns, numeric_cols, scaling=True):
    """
    Impute missing values in categorical columns using K-Nearest Neighbors (KNN) based on numeric columns.

    Parameters
    ----------
    df : pandas.DataFrame
        The DataFrame containing both categorical and numeric columns.
    string_columns : list of str
        List of column names in `df` that are categorical and need imputation for missing values.
    numeric_cols : list of str
        List of column names in `df` that are numeric and will be used for distance calculation in KNN.
    n_neighbors : int
        The number of nearest neighbors to consider for imputation.
    scaling : bool
        True: standardize numerical variables before learning NN model to determine the missing category.
        False: Use data as is.

    Returns
    -------
    pandas.DataFrame
        The input DataFrame `df` with missing values in the categorical columns imputed.

    Notes
    -----
    - The function uses K-Nearest Neighbors to find the nearest data points based on the numeric columns
      and imputes missing values in the categorical columns with the most frequent value (mode) among the neighbors.
    - The function ensures that missing categorical values are replaced by the mode of their nearest neighbors
      based on numeric data.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> df = pd.DataFrame({
    ...     'age': [25, 25, 27, 29],
    ...     'income': [50000, 60000, 65000, 7000],
    ...     'city': ['New York', np.nan, 'Los Angeles', 'San Francisco']
    ... })
    >>> _knn_catagorical(df, string_columns=['city'], numeric_cols=['age', 'income'])
          age  income           city
    0   25   50000        New York
    1   25   60000        New York
    2   27   65000     Los Angeles
    3   29    7000  San Francisco

    """
    if scaling:
        from sklearn.preprocessing import StandardScaler
        # Standardize the numeric columns ('age', 'income') for KNN
        scaler = StandardScaler()
        df_scaled = scaler.fit_transform(df[numeric_cols].copy())
        df_scaled = pd.DataFrame(df_scaled, columns=numeric_cols, index=df.index)
    else:
        df_scaled = df[numeric_cols].copy()

    # Impute categorical columns with the most frequent value
    if string_columns is not None:
        # Learn NN model
        model = NearestNeighbors(n_neighbors=np.minimum(20, df.shape[0])).fit(df_scaled)
        for col in string_columns:
            # Get all missing indexes
            missing_index = np.where(df[col].isna())[0]
            # For each missing catagory, find its nearest neighbors and impute the mode
            for row in missing_index:
                # Compute closest indices based on model.
                distances, indices = model.kneighbors(df_scaled.iloc[[row]])
                # Remove indexes that have missing labels
                indices = indices[~np.isin(indices, missing_index)]
                # All nearby rows miss the label too: use the other rows
                if len(indices) == 0:
                    _, indices = model.kneighbors(df_scaled.iloc[[row]], n_neighbors=df.shape[0])
                    indices = indices[~np.isin(indices, missing_index)]
                # There is no label to impute with
                if len(indices) == 0: break
                # Get closest label
                closest_label = df[col].iloc[indices[0]]
                # Impute
                df.iloc[row, df.columns.get_loc(col)] = closest_label

    # Return
    return df

# %%
def mice_imputer(df, max_iter=10, estimator=None, string_columns=None, scaling=True):
    logger.warning("mice_imputer() is deprecated and will be removed in a future version > 1.2.0. Use bn.impute.mice() instead.")
    return mice(df=df, max_iter=max_iter, estimator=estimator, string_columns=string_columns, scaling=scaling)

def mice(df, max_iter=10, estimator=None, string_columns=None, scaling=True):
    """Impute missing values using Multiple Imputation by Chained Equations (MICE).

    Impute missing values in a DataFrame using MICE imputation for numeric columns. String columns are not included in the encoding.

    Parameters
    ----------
    df : pandas.DataFrame
        The input DataFrame containing both numeric and string columns.
    max_iter : int, optional
        Maximum number of imputation rounds to perform (default is 10).
    estimator : estimator object, optional
        The estimator to use at each step of the round-robin imputation. If None, BayesianRidge() is used.
    string_columns : list or str, optional
        A list of column names or a single column name (string) that contains string/categorical data.
        These columns will be removed using LabelEncoder before imputation (default is None).
        ['car name', 'origin']
    scaling : bool
        True: standardize numerical variables before learning NN model to determine the missing category.
        False: Use data as is.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with imputed values. Numeric columns will have missing values filled using MICE imputation,
        and original string columns (if any) will be retained.

    Notes
    -----
    - String columns are encoded to numerical values using LabelEncoder for imputation and decoded back after the imputation process.
    - The function automatically identifies numeric columns and handles conversion to appropriate data types if necessary.
    - MICE is an iterative imputation method that models each feature with missing values as a function of other features.

    Examples
    --------
    >>> impor bnlearn as bn
    >>> df = pd.DataFrame({
    ...    'age': [25, np.nan, 27],
    ...    'income': [50000, 60000, np.nan],
    ...    'city': ['New York', np.nan, 'Los Angeles']
    ... })
    >>> bn.impute.mice(df, max_iter=5, string_columns='city')
         age   income          city
    0  25.0  50000.0      New York
    1  29.0  60000.0      Los Angeles
    2  27.0  55123.7  Los Angeles

    """
    logger.info('Start imputation using method: Multiple Imputation by Chained Equations (MICE)')
    # Set columsn to categorical or float
    df, string_columns = _typing(df, string_columns)

    # Initialize the MICE imputer
    imputer = IterativeImputer(max_iter=max_iter, estimator=estimator, random_state=0)

    # Impute only the numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputed_values = imputer.fit_transform(df[numeric_cols])

    # Create a new DataFrame for imputed numeric values
    df_imputed = pd.DataFrame(imputed_values, columns=numeric_cols, index=df.index)

    # Add the original string columns back to the imputed DataFrame if any
    if string_columns is not None:
        for col in string_columns:
            df_imputed[col] = df[col]

    # Impute categorical columns with the most frequent value
    df_imputed = _knn_catagorical(df_imputed, string_columns, numeric_cols, scaling=scaling)

    # Return
    return df_imputed


# %% Impute with the network
def network(df, model, n_samples=1000, seed=None, method='max'):
    """Impute missing values with a Bayesian network.

    Description
    -----------
    Every missing value is replaced by its most likely state (discrete) or its expected value (continuous), given all
    values that are observed in the same row. The network tells which of the observed values are informative, and how
    several missing values in one row depend on each other.

    The result is exact for discrete and continuous networks, and for mixed networks. The exception is a missing
    continuous value with a discrete child: this is computed with samples, see n_samples. Samples are also used for
    mixed networks if very many related discrete values are missing in the same row.

    Parameters
    ----------
    df : pd.DataFrame
        Data with missing values. Columns that are not in the model are returned as they are.
    model : dict
        Output of bn.parameter_learning.fit(). Discrete, linear-Gaussian or mixed (cg).
    n_samples : int, (default: 1000)
        Number of samples for a missing continuous value with a discrete child.
    seed : int, optional
        Random seed for these samples.
    method : str, (default: 'max')
        * 'max': The most likely state or the expected value, thus the best single estimate.
        * 'sample': Draw from the distribution of the missing values, given the observed values in the row. The imputed
          values vary as much as real values, and keep the relations between the variables. Use this if a new network is
          learned on the imputed data.

    Returns
    -------
    pd.DataFrame
        Copy of the data in which the missing values are imputed. A value remains missing, with a warning, if the model
        gives the observed values in the row a probability of zero, for example for a state that was not in the training data.

    Notes
    -----
    With method='max', the imputed values vary less than real values.

    Examples
    --------
    >>> import bnlearn as bn
    >>> import numpy as np
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> df_missing = df.mask(np.random.default_rng(42).random(df.shape) < 0.1)
    >>>
    >>> # Learn the network on the complete rows
    >>> complete = df_missing.dropna().astype(int)
    >>> model = bn.structure_learning.fit(complete, methodtype='hc')
    >>> model = bn.parameter_learning.fit(model, complete)
    >>>
    >>> df_imputed = bn.impute.network(df_missing, model)

    """
    if method not in ('max', 'sample'):
        raise ValueError("[bnlearn] >method [%s] is unknown. Use 'max' or 'sample'." % (method))
    nodes, order = _local_models(model)
    names = {str(col): i for i, col in enumerate(df.columns)}
    absent = [name for name in order if name not in names]
    if absent:
        raise ValueError('[bnlearn] >Variables of the model are missing in the dataframe: %s' % (absent))
    logger.info('Start imputation using method: network')
    out = df.copy()
    values = {name: df.iloc[:, names[name]].to_numpy() for name in order}
    missing = np.column_stack([pd.isna(values[name]) for name in order])

    # Rows with the same missing values that depend on each other are computed together
    groups = {}
    patterns, pattern_of_row = np.unique(missing, axis=0, return_inverse=True)
    rows_of_pattern = pd.Series(np.arange(len(df))).groupby(pattern_of_row.ravel()).indices
    for i, pattern in enumerate(patterns):
        for part in _connected(nodes, [name for name, m in zip(order, pattern) if m]):
            groups.setdefault(part, []).append(rows_of_pattern[i])

    rng = np.random.default_rng(seed)
    imputed = {name: ([], []) for name in order}
    for part, rows in tqdm(groups.items(), disable=disable_tqdm(), desc=f'{log_prefix()} Impute'):
        rows = np.concatenate(rows)
        n_comb = math.prod(len(nodes[name]['states']) for name in part if nodes[name]['kind'] != 'continuous')
        if n_comb > _MAX_COMBINATIONS:
            batches = [(rows, _impute_by_inference(model, nodes, part, values, missing, order, rows, seed, rng if method == 'sample' else None))]
        else:
            size = max(_MAX_BATCH // n_comb, 1)
            if any(nodes[n]['kind'] == 'softmax' and set(nodes[n]['local']['cont_parents']) & set(part) for n in order): size = max(size // n_samples, 1)
            batches = [(batch, _impute_exact(nodes, order, part, values, batch, n_samples, rng, method == 'sample')) for batch in np.array_split(rows, math.ceil(len(rows) / size))]
        for batch, result in batches:
            for name, (known, new) in result.items():
                imputed[name][0].append(batch[known])
                imputed[name][1].append(new[known])

    n_filled = 0
    for name, (rows, new) in imputed.items():
        if len(rows) == 0: continue
        rows = np.concatenate(rows)
        col = out.iloc[:, names[name]].copy()
        if nodes[name]['kind'] == 'continuous':
            col = col.astype(float)
            col.iloc[rows] = np.concatenate(new)
        else:
            # The result holds the position of the state
            col.iloc[rows] = pd.Series(nodes[name]['states']).to_numpy()[np.concatenate(new)]
        out.isetitem(names[name], col)
        n_filled += len(rows)
    logger.info('%d of %d missing values are imputed.' % (n_filled, missing.sum()))
    if n_filled < missing.sum():
        logger.warning('%d missing values could not be imputed: the observed values in the row are not possible according to the model.' % (missing.sum() - n_filled))
    return out


def _local_models(model):
    """Distribution of each node given its parents, and the topological order of the nodes."""
    if not isinstance(model, dict) or not (model.get('continuous_cpds') or hasattr(model.get('model'), 'get_cpds')):
        raise ValueError('[bnlearn] >The model has no parameters. Learn these first with bn.parameter_learning.fit().')
    if model_kind(model) != 'linear-gaussian': return hybrid._build_nodes(model)
    nodes = {}
    for name, (intercept, coefs, std) in bn.inference._linear_gaussian_nodes(model['model']).items():
        config = {'beta': [intercept, *coefs.values()], 'std': std, 'n': np.inf}
        local = {'variable': name, 'disc_parents': [], 'cont_parents': list(coefs), 'configs': {(): config}}
        nodes[name] = {'kind': 'continuous', 'local': local, 'parents': list(coefs)}
    return nodes, list(nodes)


def _connected(nodes, missing):
    """Split the missing variables in parts that are independent given the observed variables.

    Variables depend on each other if they occur in the same local distribution: a node and its parents.
    """
    families = [{name, *node['parents']}.intersection(missing) for name, node in nodes.items()]
    families = [family for family in families if family]
    todo = set(missing)
    while todo:
        part = {todo.pop()}
        while True:
            larger = part.union(*(family for family in families if family & part))
            if larger == part: break
            part = larger
        todo -= part
        yield tuple(name for name in missing if name in part)


def _impute_exact(nodes, order, part, values, rows, n_samples, rng, sample=False):
    """Impute one part of the missing variables, by adding up all combinations of the discrete states.

    Returns {name: (known, new)}, with the position of the most likely state or the expected value for each row. With
    sample=True, all variables are drawn together from their distribution.
    """
    discrete = [name for name in part if nodes[name]['kind'] != 'continuous']
    continuous = [name for name in order if name in part and name not in discrete]
    codes = np.array(list(itertools.product(*(range(len(nodes[name]['states'])) for name in discrete))), dtype=int)
    n_comb = len(codes)
    n = len(rows) * n_comb

    # One row for each combination
    family = [name for name in order if name in part or set(nodes[name]['parents']) & set(part)]
    columns = {v for name in family for v in (name, *nodes[name]['parents'])} - set(part)
    data = {name: np.repeat(values[name][rows], n_comb) for name in columns}
    for i, name in enumerate(discrete):
        data[name] = np.tile(pd.Series(nodes[name]['states']).to_numpy()[codes[:, i]], len(rows))

    # Log-probability of each combination together with the observed values
    logp = np.zeros(n)
    # With only tables, a probability of zero is exact. A regression can also round a very small one to zero
    zero = -np.inf if all(nodes[name]['kind'] == 'tabular' for name in family) else None
    gaussian, softmax = [], []
    for name in family:
        if not {name, *nodes[name]['parents']} & set(continuous):
            logp += np.nan_to_num(_node_loglik(name, nodes[name], pd.DataFrame({v: data[v] for v in (name, *nodes[name]['parents'])})), nan=-np.inf, neginf=zero)
        elif nodes[name]['kind'] == 'softmax': softmax.append(name)
        else: gaussian.append(name)
    if continuous:
        mean, spread, loglik = _gaussian_posterior(nodes, gaussian, continuous, data, n)
        logp += loglik
        if softmax:
            mean, loglik = _reweight(nodes, softmax, continuous, data, mean, spread, n_samples, rng, sample)
            logp += loglik

    logp = logp.reshape(len(rows), n_comb)
    total = logsumexp(logp, axis=1)
    known = np.isfinite(total)
    with np.errstate(invalid='ignore'):
        prob = np.exp(logp - total[:, None])
    out = {}
    if sample:
        # Draw a combination of states, and then the continuous values that belong to it
        draw = (rng.random(len(rows))[:, None] > np.nan_to_num(prob).cumsum(axis=1)).sum(axis=1)
        last = n_comb - 1 - (np.nan_to_num(prob) > 0)[:, ::-1].argmax(axis=1)
        draw = np.minimum(draw, last)
        for i, name in enumerate(discrete):
            out[name] = (known, codes[draw, i])
        if continuous:
            picked = np.arange(len(rows)) * n_comb + draw
            new = mean[picked]
            if not softmax: new = new + (spread[picked] @ rng.standard_normal((len(rows), spread.shape[2], 1)))[:, :, 0]
            for i, name in enumerate(continuous):
                out[name] = (known, new[:, i])
        return out
    for i, name in enumerate(discrete):
        marginal = np.column_stack([prob[:, codes[:, i] == k].sum(axis=1) for k in range(len(nodes[name]['states']))])
        out[name] = (known, marginal.argmax(axis=1))
    for i, name in enumerate(continuous):
        # A combination that is not possible has no mean
        out[name] = (known, np.where(prob > 0, prob * mean[:, i].reshape(prob.shape), 0).sum(axis=1))
    return out


def _gaussian_posterior(nodes, gaussian, continuous, data, n):
    """Distribution of the missing continuous variables, given the observed children.

    Every variable is written as mu + W @ e, with e independent standard normal noise terms: one for each variable in
    gaussian, which are the missing continuous variables and their observed continuous children.

    Returns the mean (n, n_missing), the matrix (n, n_missing, n_noise) that gives the spread around it, and the
    log-likelihood of the observed children.
    """
    mu, W = {}, {}
    known = np.ones(n, dtype=bool)
    for i, name in enumerate(gaussian):
        local = nodes[name]['local']
        beta = np.zeros((n, len(local['cont_parents']) + 1))
        std = np.ones(n)
        for key, idx in hybrid._config_rows(data, local['disc_parents'], n).items():
            config = local['configs'].get(key)
            # Same rule as in cross-validation: a regression requires more rows than coefficients
            if config is None or config['n'] <= beta.shape[1]:
                known[idx] = False
            else:
                beta[idx], std[idx] = config['beta'], config['std']
        mu[name] = beta[:, 0].copy()
        W[name] = np.zeros((n, len(gaussian)))
        W[name][:, i] = std
        for j, parent in enumerate(local['cont_parents'], start=1):
            mu[name] += beta[:, j] * (mu[parent] if parent in continuous else data[parent].astype(float))
            if parent in continuous: W[name] += beta[:, [j]] * W[parent]

    mean = np.column_stack([mu[name] for name in continuous])
    spread = np.stack([W[name] for name in continuous], axis=1)
    loglik = np.where(known, 0.0, -np.inf)
    children = [name for name in gaussian if name not in continuous]
    if children:
        Z = np.stack([W[name] for name in children], axis=1)
        scale = np.linalg.norm(Z, axis=2)
        Z = Z / scale[:, :, None]
        z = np.column_stack([data[name].astype(float) - mu[name] for name in children]) / scale
        # Children that are (almost) copies of each other do not count twice
        eigval, eigvec = np.linalg.eigh(Z @ Z.transpose(0, 2, 1))
        eigval = np.maximum(eigval, 1e-12)
        gain = spread @ Z.transpose(0, 2, 1) @ (eigvec / eigval[:, None, :]) @ eigvec.transpose(0, 2, 1)
        mean = mean + (gain @ z[:, :, None])[:, :, 0]
        spread = spread - gain @ Z
        projected = (z[:, None, :] @ eigvec)[:, 0, :]
        loglik = loglik - 0.5 * (projected ** 2 / eigval + np.log(eigval) + np.log(2 * np.pi)).sum(axis=1) - np.log(scale).sum(axis=1)
    return mean, spread, loglik


def _reweight(nodes, softmax, continuous, data, mean, spread, n_samples, rng, sample):
    """Include the discrete children of the missing continuous variables, by weighting samples of these variables.

    Returns the weighted mean, or one of the samples with sample=True, and the log-likelihood of the children.
    """
    noise = rng.standard_normal((math.ceil(n_samples / 2), spread.shape[2]))
    noise = np.concatenate([noise, -noise])
    samples = mean[:, None, :] + noise @ spread.transpose(0, 2, 1)
    n, n_samples = samples.shape[:2]
    logw = np.zeros(n * n_samples)
    for name in softmax:
        expanded = {v: samples[:, :, continuous.index(v)].ravel() if v in continuous else np.repeat(data[v], n_samples) for v in (name, *nodes[name]['parents'])}
        logw += np.nan_to_num(_node_loglik(name, nodes[name], pd.DataFrame(expanded)), nan=-np.inf)
    logw = logw.reshape(n, n_samples)
    total = logsumexp(logw, axis=1)
    with np.errstate(invalid='ignore'):
        weights = np.exp(logw - total[:, None])
    if sample:
        picked = (rng.random(n)[:, None] > np.nan_to_num(weights).cumsum(axis=1)).sum(axis=1)
        return samples[np.arange(n), np.minimum(picked, n_samples - 1)], total - np.log(n_samples)
    return (weights[:, :, None] * samples).sum(axis=1), total - np.log(n_samples)


def _impute_by_inference(model, nodes, part, values, missing, order, rows, seed, rng=None):
    """Impute one part of the missing variables with one query for each row and variable.

    With rng, the variables are drawn one by one, each given the values that are already drawn.
    """
    out = {name: (np.zeros(len(rows), dtype=bool), np.zeros(len(rows), dtype=float if nodes[name]['kind'] == 'continuous' else int)) for name in part}
    for i, row in enumerate(rows):
        evidence = {name: values[name][row] for name, m in zip(order, missing[row]) if not m}
        for name in part:
            try:
                query = bn.inference.fit(model, variables=[name], evidence=evidence, to_df=False, seed=seed, verbose='error')
            except (KeyError, ValueError):
                continue  # The evidence is not possible
            result = query.means[name] if nodes[name]['kind'] == 'continuous' else query.values
            if rng is not None and np.all(np.isfinite(result)):
                if nodes[name]['kind'] == 'continuous':
                    result = evidence[name] = rng.normal(result, query.stds[name])
                else:
                    evidence[name] = query.state_names[name][rng.choice(len(result), p=result / result.sum())]
                    result = np.array([state == evidence[name] for state in query.state_names[name]], dtype=float)
            if np.all(np.isfinite(result)):
                out[name][0][i] = True
                out[name][1][i] = result if nodes[name]['kind'] == 'continuous' else nodes[name]['states'].index(query.state_names[name][np.argmax(result)])
    return out


# %%
def _typing(df, string_columns):
    # Use a copy, so that the input data does not change
    df = df.copy()
    # Convert string columns to categorical and then encode them
    if string_columns is not None:
        if isinstance(string_columns, str):
            string_columns = [string_columns]
        # Encode string columns if specified
        for col in string_columns:
            df[col] = df[col].astype('category')

    # Convert the remaining numeric columns to float (if not already)
    for col in df.columns:
        try:
            if (string_columns is None) or (not np.isin(col, string_columns)):
                df[col] = df[col].astype(float)
                logger.debug(f'float: {col}')
        except (TypeError, ValueError):
            logger.debug(f'Category forced: {col}')
            if string_columns is None: string_columns = []
            string_columns = string_columns + [col]
            # Keep the missing values: as text they would become the value 'nan', and are then not imputed
            df[col] = df[col].astype(str).where(df[col].notna())

    return df, string_columns
