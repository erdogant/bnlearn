"""Shared utilities for bnlearn structure and parameter learning."""
# ------------------------------------
# Name        : utils.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import logging
import numpy as np
import pandas as pd
from ismember import ismember
from datetime import datetime

logger = logging.getLogger('bnlearn')

# Optional TRACE level (also registered in bnlearn.__init__)
if not hasattr(logging, 'TRACE'):
    logging.TRACE = 5
    logging.addLevelName(logging.TRACE, 'TRACE')

# %% LOGGER
def get_logger():
    """Return the bnlearn package logger."""
    return logger


def _resolve_level(verbose):
    """Translate a verbose value (None, int, or str) into a logging level."""
    if verbose is None or verbose in (0, 'silent', 'off', 'no', 'None'):
        level = logging.CRITICAL + 1
    elif isinstance(verbose, str):
        name = verbose.strip().lower()
        mapping = {
            'critical': logging.CRITICAL,
            'error': logging.ERROR,
            'warning': logging.WARNING,
            'warn': logging.WARNING,
            'info': logging.INFO,
            'debug': logging.DEBUG,
            'trace': getattr(logging, 'TRACE', 5),
        }
        if name not in mapping:
            raise ValueError(f'[bnlearn] Unknown log level: {verbose}')
        level = mapping[name]
    elif isinstance(verbose, int):
        if verbose >= 10:
            level = verbose
        else:
            legacy = {
                1: logging.ERROR,
                2: logging.WARNING,
                3: logging.INFO,
                4: logging.DEBUG,
                5: getattr(logging, 'TRACE', 5),
                6: logging.CRITICAL + 1,
            }
            level = legacy.get(verbose, logging.INFO)
    else:
        raise TypeError(f'[bnlearn] verbose must be str, int, or None; got {type(verbose)}')
    return level


def set_logger(verbose='info'):
    """Set the bnlearn logger level.

    Parameters
    ----------
    verbose : str or int or None
        * None, 0, 'silent', 'off' -> nothing
        * 'error' / 40
        * 'warning' / 30
        * 'info' / 20  (default)
        * 'debug' / 10
        * 'trace' / 5
        Legacy ints 1..5 (error..trace) are still accepted.
    """
    level = _resolve_level(verbose)
    # logger.setLevel(level)
    # Apply level on the package logger. Keep handlers at the lowest level so
    # that *only* the logger level controls what is emitted (raising a handler
    # to WARNING would permanently hide DEBUG even after set_logger('debug')).
    _apply_level('bnlearn', level)
    # Keep dependency loggers in sync. df2onehot's own set_logger() is unreliable.
    _apply_level('hnet', level)
    _apply_level('df2onehot', level)
    _apply_level('d3blocks', level)

    return level


class verbose_scope:
    """Temporarily apply a verbose level to the bnlearn logger inside a function call.

    ``verbose=None`` leaves the global level (see :func:`set_logger`) untouched. Any other value
    (0, 'silent', 'warning', 3, 'info', ...) is applied for the duration of the call and restored
    afterwards, so ``bn.inference.fit(model, ..., verbose=0)`` is silent without changing the
    global setting.

    Examples
    --------
    >>> with verbose_scope(0):
    >>>     ...  # nothing is printed
    """

    def __init__(self, verbose=None):
        self.verbose = verbose
        self._old = None

    def __enter__(self):
        if self.verbose is not None:
            self._old = logger.level
            logger.setLevel(_resolve_level(self.verbose))
        return self

    def __exit__(self, *exc):
        if self._old is not None:
            logger.setLevel(self._old)
        return False


def is_verbose(level=logging.INFO):
    """True when the bnlearn logger prints messages of this level (default INFO)."""
    return logger.isEnabledFor(level)



def _apply_level(name, level):
    """Set *level* on logger *name* and all of its existing children."""
    pkg = logging.getLogger(name)
    pkg.setLevel(level)
    for handler in pkg.handlers:
        # Handler stays open; logger level is the filter.
        handler.setLevel(logging.DEBUG)

    prefix = name + '.'
    for child_name in list(logging.Logger.manager.loggerDict):
        if child_name.startswith(prefix):
            logging.getLogger(child_name).setLevel(level)


def log_prefix(level='INFO'):
    """Return a logger-formatted prefix suitable for tqdm descriptions.

    Examples
    --------
    >>> from hnet.utils import log_prefix
    >>> print(log_prefix())
    [15-11-2026 11:39:05] [hnet] [INFO]
    """
    return (
        f'[{datetime.now().strftime("%d-%m-%Y %H:%M:%S")}] '
        f'[{logger.name}] '
        f'[{level}]'
    )


def disable_tqdm():
    """Return True when tqdm progress bars should be disabled (level >= WARNING)."""
    return logging.getLogger('hnet').getEffectiveLevel() >= logging.WARNING


# %%  Convert vector into sparse dataframe
def vec2df(source, target, weights=None):
    """Convert source-target edges into sparse dataframe.

    vec2df overview
    ----------------
    Convert edges between source and target into a dataframe based on the weight.
    A weight of 2 will result that a row with the edge is created 2x.

    Parameters
    ----------
    source : array-like
        The source node.
    target : array-like
        The target node.
    weights : array-like of int
        The weights between the source-target values.

    Returns
    -------
    pd.DataFrame

    Examples
    --------
    >>> import bnlearn as bn
    >>> source = ['Cloudy', 'Cloudy', 'Sprinkler', 'Rain']
    >>> target = ['Sprinkler', 'Rain', 'Wet_Grass', 'Wet_Grass']
    >>> weights = [1, 2, 1, 3]
    >>> df = bn.vec2df(source, target, weights=weights)

    >>> import bnlearn as bn
    >>> vec = bn.fetch("stormofswords", as_dataframe=True)
    >>> df = bn.vec2df(vec['source'], vec['target'], weights=vec['weight'])

    """
    if isinstance(source, (pd.DataFrame, pd.Series)):
        source = source.values
    if isinstance(target, (pd.DataFrame, pd.Series)):
        target = target.values
    if isinstance(weights, (pd.DataFrame, pd.Series)):
        weights = weights.values

    rows = []
    edges = list(zip(source, target))
    if weights is None:
        weights = np.ones_like(source).astype(int)

    columns = np.unique(np.c_[source, target].ravel())
    for i, edge in enumerate(edges):
        row = [np.logical_or(columns == edge[0], columns == edge[1])] * int(weights[i])
        rows = rows + row

    return pd.DataFrame(np.array(rows), columns=columns)


# %%  Convert source/target vectors into adjacency matrix
def vec2adjmat(source, target, weights=None, symmetric: bool = True, aggfunc='sum') -> pd.DataFrame:
    """Convert source and target into adjacency matrix.

    Parameters
    ----------
    source : list
        The source node.
    target : list
        The target node.
    weights : list of int
        The weights between the source-target values.
    symmetric : bool, optional
        Make the adjacency matrix symmetric with the same number of rows as
        columns. The default is True.
    aggfunc : str, optional
        Aggregate function in case multiple values exist for the same
        relationship. 'sum' (default).

    Returns
    -------
    pd.DataFrame
        Adjacency matrix.

    Examples
    --------
    >>> source = ['Cloudy', 'Cloudy', 'Sprinkler', 'Rain']
    >>> target = ['Sprinkler', 'Rain', 'Wet_Grass', 'Wet_Grass']
    >>> vec2adjmat(source, target)

    >>> weights = [1, 2, 1, 3]
    >>> vec2adjmat(source, target, weights=weights)

    """
    if len(source) != len(target):
        raise ValueError('[bnlearn] >Source and Target should have equal elements.')
    if weights is None:
        weights = [1] * len(source)
    logger.info('Converting source-target into adjacency matrix..')
    df = pd.DataFrame(np.c_[source, target], columns=['source', 'target'])
    adjmat = pd.crosstab(df['source'], df['target'], values=weights, aggfunc=aggfunc).fillna(0)
    nodes = np.unique(list(adjmat.columns.values) + list(adjmat.index.values))

    if symmetric:
        logger.info('Making the matrix symmetric..')
        IA, _ = ismember(nodes, adjmat.columns.values)
        node_columns = nodes[~IA]
        if len(node_columns) > 0:
            df_new_columns = pd.DataFrame(0, index=adjmat.index, columns=node_columns)
            adjmat = pd.concat([adjmat, df_new_columns], axis=1)

        IA, _ = ismember(nodes, adjmat.index.values)
        node_rows = nodes[~IA]
        if len(node_rows) > 0:
            df_new_rows = pd.DataFrame(0, index=node_rows, columns=adjmat.columns)
            adjmat = pd.concat([adjmat, df_new_rows], axis=0)

        logger.debug('Order columns and rows.')
        _, IB = ismember(adjmat.columns.values, adjmat.index.values)
        adjmat = adjmat.iloc[IB, :]
        adjmat.index.name = 'source'
        adjmat.columns.name = 'target'

    adjmat.columns = adjmat.columns.astype(str)
    return adjmat


# %%  Convert adjacency matrix into source/target vector
def adjmat2vec(adjmat, min_weight=1):
    """Convert adjacency matrix into vector with source and target.

    Parameters
    ----------
    adjmat : pd.DataFrame
        Adjacency matrix.
    min_weight : float
        Edges are returned with a minimum weight.

    Returns
    -------
    pd.DataFrame
        Nodes that are connected based on source and target.

    Examples
    --------
    >>> import bnlearn as bn
    >>> source = ['Cloudy', 'Cloudy', 'Sprinkler', 'Rain']
    >>> target = ['Sprinkler', 'Rain', 'Wet_Grass', 'Wet_Grass']
    >>> adjmat = vec2adjmat(source, target)
    >>> vector = bn.adjmat2vec(adjmat)

    """
    adjmat = adjmat.stack().reset_index()
    adjmat.columns = ['source', 'target', 'weight']
    Iloc1 = adjmat['source'] != adjmat['target']
    Iloc2 = adjmat['weight'] >= min_weight
    Iloc = Iloc1 & Iloc2
    adjmat = adjmat.loc[Iloc, :]
    adjmat.reset_index(drop=True, inplace=True)
    return adjmat


# %%  Put the columns in the order of the rows
def _align_columns(adjmat):
    """Put the columns in the order of the rows, if both have the same names."""
    position = {name: i for i, name in enumerate(adjmat.columns)}
    if len(position) == adjmat.shape[0] == adjmat.shape[1] and set(position) == set(adjmat.index):
        adjmat = adjmat.iloc[:, [position[name] for name in adjmat.index]]
    return adjmat


# %%  Convert adjacency matrix to dict
def adjmat2dict(adjmat):
    """Convert adjacency matrix to dict.

    Parameters
    ----------
    adjmat : pd.DataFrame
        Adjacency matrix.

    Returns
    -------
    dict
        Graph as adjacency dict.

    """
    adjmat = _align_columns(adjmat).astype(bool)
    graph = {}
    rows = adjmat.index.values
    for r in rows:
        graph.update({r: list(rows[adjmat.loc[r, :]])})
    return graph

# %%
def filter_df(adjmat, df):
    """Adjacency matrix and dataframe columns are checked for consistency."""
    remcols = df.columns[~np.isin(df.columns.values, adjmat.columns.values)].values
    if len(remcols)>0:
        logger.info('Removing columns from dataframe to make consistent with DAG [%s]' %(remcols))
        df.drop(labels=remcols, axis=1, inplace=True)
    return df


# %%  Normalise weights into [minscale, maxscale]
def _normalize_weights(weights, minscale=1, maxscale=5):
    """Scale *weights* linearly into [minscale, maxscale].

    Parameters
    ----------
    weights : np.ndarray
        1-D array of raw weights.
    minscale : float
        Lower bound of the output range. Default 1.
    maxscale : float
        Upper bound of the output range. Default 5.

    Returns
    -------
    np.ndarray
        Scaled weights.

    """
    from sklearn.preprocessing import MinMaxScaler

    # Ensure we operate on a numpy array
    weights = np.asarray(weights)
    # If the input is empty, return an empty 1-D float array.
    if weights.size == 0:
        return np.array([], dtype=float)

    # Reshape 1-D array into column vector expected by sklearn
    if weights.ndim == 1:
        weights = weights.reshape(-1, 1)

    # Fit-transform into the requested feature range and return 1-D array
    weights = MinMaxScaler(feature_range=(minscale, maxscale)).fit_transform(weights).flatten()
    return weights


def infer_data_type(df):
    """Classify columns as discrete or continuous for score / CI / parameter selection.

    Numeric columns with many distinct values are treated as continuous;
    low-cardinality integer (and non-numeric) columns as discrete.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.

    Returns
    -------
    dict
        Keys: 'dtype' ('discrete' | 'continuous' | 'mixed'),
        'discrete' (list of column names), 'continuous' (list of column names).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError('[bnlearn] >Expected a pandas DataFrame.')

    n_samples = max(len(df), 1)
    cardinality_threshold = max(10, int(0.05 * n_samples))

    continuous = []
    discrete = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            discrete.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            nuniq = int(series.nunique(dropna=True))
            if pd.api.types.is_integer_dtype(series) and nuniq <= cardinality_threshold:
                discrete.append(col)
            else:
                continuous.append(col)
        else:
            discrete.append(col)

    if len(continuous) == 0:
        dtype = 'discrete'
    elif len(discrete) == 0:
        dtype = 'continuous'
    else:
        dtype = 'mixed'

    return {
        'dtype': dtype,
        'discrete': discrete,
        'continuous': continuous,
    }


def default_scoretype(data_type):
    """Map detected data type to a default structure score."""
    if data_type == 'continuous':
        return 'bic-g'
    if data_type == 'mixed':
        return 'bic-cg'
    return 'bic'


def default_ci_test(data_type, ci_test):
    """Pick a CI test that matches the data type when ci_test is 'auto'."""
    if ci_test != 'auto':
        return ci_test
    if data_type == 'continuous':
        return 'pearsonr'
    if data_type == 'mixed':
        return 'mixed'
    return 'chi_square'


def tiers2blacklist(tiers):
    """Create a black list from the order in time (or any other known order) of the variables.

    Every edge from a later tier to an earlier tier is black listed. Edges within a tier are allowed in both directions.

    Parameters
    ----------
    tiers : list
        The first tier is the earliest.
            * [['age', 'sex'], ['smoking'], ['cancer', 'dyspnoea']] : list of tiers, with one or more variables per tier.
            * ['age', 'smoking', 'cancer'] : complete order; every variable is its own tier.

    Returns
    -------
    list of tuple
        Edges (source, target) that are not allowed.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('sprinkler', as_dataframe=True)
    >>> black_list = bn.tiers2blacklist([['Cloudy'], ['Rain', 'Sprinkler'], ['Wet_Grass']])
    >>> model = bn.structure_learning.fit(df, methodtype='hc', black_list=black_list, bw_list_method='edges')

    """
    tiers = [[tier] if isinstance(tier, str) else list(tier) for tier in tiers]
    nodes = [node for tier in tiers for node in tier]
    duplicates = sorted({node for node in nodes if nodes.count(node) > 1})
    if duplicates:
        raise ValueError('[bnlearn] >Variables can only be in one tier: %s' % (duplicates))
    return [(late, early) for i, tier in enumerate(tiers) for early in tier for later in tiers[i + 1:] for late in later]


def dedup(df, threshold=0.9):
    """Remove continuous columns that are almost a copy of another column.

    Two columns with a very high correlation contain nearly the same information. Structure learning can then not tell which
    of them is connected to the other variables, and the coefficients in parameter learning are not reliable.

    Parameters
    ----------
    df : pd.DataFrame
        Input data. Discrete columns are not changed.
    threshold : float, (default: 0.9)
        A column is removed if the absolute (Pearson) correlation with a column that is kept is larger than the threshold.
        The first of the two columns is kept: change the order of the columns to keep another one.

    Returns
    -------
    pd.DataFrame
        Data without the removed columns.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('auto_mpg', as_dataframe=True)
    >>> df_new = bn.dedup(df, threshold=0.9)
    >>> print(set(df.columns) - set(df_new.columns))

    """
    if not 0 < threshold <= 1: raise ValueError('[bnlearn] >threshold must be larger than 0, and 1 at most.')
    corr = df[infer_data_type(df)['continuous']].astype(float).corr().abs()
    keep, remove = [], []
    for col in corr.columns:
        similar = [other for other in keep if corr.loc[col, other] > threshold]
        if similar:
            logger.info('Column [%s] is removed: the absolute correlation with [%s] is %.3f.' % (col, similar[0], corr.loc[col, similar[0]]))
            remove.append(col)
        else:
            keep.append(col)
    return df.drop(columns=remove)


def edges_and_nodes_from_adjmat(adjmat):
    """Return edge list and node list from an adjacency matrix DataFrame.

    Parameters
    ----------
    adjmat : pandas.DataFrame
        Square adjacency matrix (rows/columns = node names).

    Returns
    -------
    edges : list of tuple
        (source, target) pairs where the matrix entry is non-zero / True.
    nodes : list
        Node names as strings.
    """
    nodes = list(adjmat.columns.astype(str))
    edges = []
    for src, row in adjmat.iterrows():
        for tgt, val in row.items():
            try:
                if float(val) != 0:
                    edges.append((str(src), str(tgt)))
            except (TypeError, ValueError):
                pass
    return edges, nodes


# %% Model-type helpers
def model_kind(model):
    """Return 'discrete' | 'linear-gaussian' | 'cg' from a bnlearn result dict."""
    if not isinstance(model, dict):
        return 'discrete'
    if model.get('continuous_cpds'):
        return 'cg'
    m = model.get('model')
    if m is not None and 'LinearGaussian' in type(m).__name__:
        return 'linear-gaussian'
    cfg = model.get('config') or {}
    method = str(cfg.get('method', '')).lower()
    if method in ('linear-gaussian', 'lg'):
        return 'linear-gaussian'
    if method in ('cg', 'conditional-gaussian'):
        return 'cg'
    return 'discrete'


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
