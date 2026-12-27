"""Discritize module."""
# ------------------------------------
# Name        : discretize.py
# Author      : E.Taskesen
# Contact     : erdogant@gmail.com
# Licence     : See licences
# ------------------------------------

import logging
logger = logging.getLogger("bnlearn")

from typing import Tuple, List
import numpy as np
import pandas as pd
# from .learn_discrete_bayes_net import discretize_all
import bnlearn


def discretize(
    data: pd.DataFrame,
    edges: List[Tuple[str, str]] = None,
    continuous_columns: List[str] = None,
    max_iterations=8,
    method='bayesian',
    bins=3,
    initial_bins=20,
    ) -> pd.DataFrame:
    """
    Discretize the continuous columns in a pandas DataFrame.

    The method 'bayesian' is based on a given graph. The other methods do not require a graph, and can therefore be used
    before structure learning.

    Parameters
    ----------
    data : pandas DataFrame
        The data to be discretized.
    edges : list of tuple of str
        A list of edges representing the graph. Only for method='bayesian', which requires it.
    continuous_columns : list of str
        The names of the columns in the DataFrame that should be discretized. Required for method='bayesian'.
        The default for the other methods is all columns that are detected as continuous.
    max_iterations : int, optional
        The maximum number of iterations to use when optimizing (default is 8). Only for method='bayesian'.
    method : str, (default: 'bayesian')
        * 'bayesian'  : Find the number of intervals and the breaks that fit best with the graph.
        * 'quantile'  : Intervals with the same number of rows.
        * 'interval'  : Intervals with the same width.
        * 'hartemink' : Start with many small intervals (initial_bins, quantiles), and join neighboring intervals step by step.
          Each step joins the two intervals for which the least information about the other columns is lost.
    bins : int or dict, (default: 3)
        Number of intervals, for the methods 'quantile', 'interval' and 'hartemink'. Use a dictionary for a
        different number per column: {'temperature': 4, 'pressure': 3}.
    initial_bins : int, (default: 20)
        Number of intervals to start with, for method='hartemink'.

    Returns
    -------
    pandas DataFrame
        The discretized DataFrame where every continuous column is converted
        into categories.

    Examples
    --------
    >>> import bnlearn as bn
    >>> df = bn.fetch('auto_mpg', as_dataframe=True)
    >>> df_disc = bn.discretize(df, method='hartemink', bins=3)
    >>> model = bn.structure_learning.fit(df_disc, methodtype='hc')

    References
    ----------
    * Hartemink, Principled computational methods for the validation and discovery of genetic regulatory networks, PhD thesis, MIT, 2001

    """
    if method in ('quantile', 'interval', 'hartemink'):
        return _discretize_without_graph(data, continuous_columns, method, bins, initial_bins)
    if method != 'bayesian':
        raise ValueError("[bnlearn] >method [%s] is unknown. Use one of ['bayesian', 'quantile', 'interval', 'hartemink']." % (method,))
    if edges is None or continuous_columns is None:
        raise ValueError("[bnlearn] >method='bayesian' requires edges and continuous_columns. Use method='hartemink', 'quantile' or 'interval' without a graph.")

    # Convert columns that are object into numerical. Use a copy, so that the input data does not change
    original = data
    data = _convert_non_numerical_columns(data.copy())
    nodes = list(data.columns)
    graph = _bayes_net_graph(nodes, edges)
    continuous_index = [nodes.index(c) for c in continuous_columns]

    data_disc, continuous_edges = bnlearn.discretize_all(
        data,
        graph,
        continuous_index,
        max_iterations,
    )

    continuous_columns = sorted(continuous_columns, key=lambda x: data.columns.get_loc(x))
    
    # Extend the breaks to the left with 1% to deal with (open,closed] intervals
    for i, col in enumerate(continuous_columns):
        breaks = continuous_edges[i]
        breaks[0] -= 0.01 * (breaks[-1] - breaks[0])
        interval_index = pd.IntervalIndex.from_breaks(breaks)
        dtype = pd.CategoricalDtype(interval_index, ordered=True)

        # TODO Let bnlearn.discretize_all return values starting from zero instead of from one
        data_disc[col] = pd.Categorical.from_codes(data_disc[col] - 1, dtype=dtype)

    # The numbers are only needed to find the intervals. Return the states of the other columns as in the input
    for col in data.columns.difference(continuous_columns, sort=False):
        data_disc[col] = original[col]

    return data_disc


def _discretize_without_graph(data, columns, method, bins, initial_bins):
    """Discretize with the methods 'quantile', 'interval' and 'hartemink'. Missing values remain missing."""
    if columns is None:
        columns = bnlearn.utils.infer_data_type(data)['continuous']
    elif isinstance(columns, str):
        columns = [columns]
    unknown = [col for col in columns if col not in data.columns]
    if unknown: raise ValueError('[bnlearn] >Columns that are not in the data: %s' % (unknown))
    n_bins = {col: bins.get(col, 3) if isinstance(bins, dict) else bins for col in columns}
    if any(n < 2 for n in n_bins.values()) or (method == 'hartemink' and any(n > initial_bins for n in n_bins.values())):
        raise ValueError('[bnlearn] >bins must be 2 or larger, and not larger than initial_bins.')

    values = {col: data[col].to_numpy(dtype=float, na_value=np.nan) for col in columns}
    breaks = {}
    for col in columns:
        x = values[col][~np.isnan(values[col])]
        if len(x) == 0 or x.min() == x.max() or not np.all(np.isfinite(x)):
            raise ValueError('[bnlearn] >Column [%s] can not be discretized: it is constant, empty or contains infinite values.' % (col))
        if method == 'interval':
            breaks[col] = np.linspace(x.min(), x.max(), n_bins[col] + 1)
        else:
            # Equal values can result in equal breaks
            breaks[col] = np.unique(np.quantile(x, np.linspace(0, 1, (initial_bins if method == 'hartemink' else n_bins[col]) + 1)))
        if len(breaks[col]) <= n_bins[col]:
            logger.warning('Column [%s] has %d instead of %d intervals, because many rows have the same value.' % (col, len(breaks[col]) - 1, n_bins[col]))
    if method == 'hartemink':
        breaks = _hartemink(data, values, breaks, n_bins)

    out = data.copy()
    for col in columns:
        codes = _interval_codes(values[col], breaks[col])
        # Extend the breaks to the left with 1% to deal with (open,closed] intervals
        breaks[col][0] -= 0.01 * (breaks[col][-1] - breaks[col][0])
        dtype = pd.CategoricalDtype(pd.IntervalIndex.from_breaks(breaks[col]), ordered=True)
        out[col] = pd.Categorical.from_codes(codes, dtype=dtype)
    return out


def _interval_codes(x, breaks):
    """Position of the interval (left, right] for each value, and -1 for a missing value. The first interval includes its left side."""
    return np.where(np.isnan(x), -1, np.searchsorted(breaks[1:-1], x, side='left'))


def _hartemink(data, values, breaks, n_bins):
    """Join neighboring intervals until each column has n_bins intervals. The other columns of the data are used, but do not change."""
    if data.shape[1] < 2: raise ValueError("[bnlearn] >method='hartemink' requires two or more columns.")
    codes = {col: _interval_codes(values[col], breaks[col]) if col in values else pd.factorize(data[col])[0] for col in data.columns}

    def xlogx(n): return n * np.log(np.maximum(n, 1))

    def loss(col):
        """Total mutual information with the other columns that is lost by joining each interval with the next one."""
        total = 0
        for other in data.columns:
            if other == col: continue
            known = (codes[col] >= 0) & (codes[other] >= 0)
            if not known.any(): continue
            counts = np.zeros((len(breaks[col]) - 1, codes[other].max() + 1))
            np.add.at(counts, (codes[col][known], codes[other][known]), 1)
            rows = counts.sum(axis=1)
            joint = (xlogx(counts[:-1]) + xlogx(counts[1:]) - xlogx(counts[:-1] + counts[1:])).sum(axis=1)
            total = total + (joint - xlogx(rows[:-1]) - xlogx(rows[1:]) + xlogx(rows[:-1] + rows[1:])) / known.sum()
        return total

    while True:
        todo = [col for col in values if len(breaks[col]) - 1 > n_bins[col]]
        if not todo: return breaks
        for col in todo:
            i = int(np.argmin(loss(col)))
            breaks[col] = np.delete(breaks[col], i + 1)
            codes[col] = _interval_codes(values[col], breaks[col])


def _convert_non_numerical_columns(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = pd.Categorical(df[column])
            df[column] = df[column].cat.codes

    return df

def _bayes_net_graph(nodes: List[str], edges: List[Tuple[str, str]]):
    """Bayes net graph.
    >>> nodes = ['A', 'B', 'C', 'D']
    >>> edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')]
    >>> _bayes_net_graph(nodes, edges)
    [0, (0, 1), (0, 2), (2, 1, 3)]
    """
    sources_and_target = [[target] for target in range(len(nodes))]

    for source_node, target_node in edges:
        source = nodes.index(source_node)
        target = nodes.index(target_node)
        sources_and_target[target].insert(0, source)

    return [
        tuple(st for st in sts) if len(sts) > 1 else sts[0]
        for sts in sources_and_target
    ]


def discretize_value(dtype, value):
    """
    Discretize a numeric value by looking it up in the pandas IntervalIndex.

    Parameters
    ----------
    dtype : pandas.Series or pandas.CategoricalDtype
        The dtype of the pandas Series to use for discretization.
        If a Series is passed, its dtype will be used.
    value : numeric
        The value to discretize.

    Returns
    -------
    pandas.Interval
        The interval in the IntervalIndex that contains the value.

    Raises
    ------
    AttributeError
        If the dtype is not a pandas IntervalIndex CategoricalDtype.
    """
    if isinstance(dtype, pd.Series):
        dtype = dtype.dtype

    if dtype != "category" or not isinstance(dtype.categories, pd.IntervalIndex):
        raise AttributeError("Only IntervalIndex categories supported")

    return dtype.categories[dtype.categories.get_loc(value)]
