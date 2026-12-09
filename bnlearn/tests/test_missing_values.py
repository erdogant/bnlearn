"""Tests for missing-value handling in structure_learning.fit."""

import numpy as np
import pandas as pd
import pytest

import bnlearn as bn


def _frame(na_columns=()):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        'a': rng.normal(0, 1, 50).round(3),
        'b': rng.normal(5, 2, 50).round(3),
        'c': rng.normal(10, 3, 50).round(3),
    })
    for column, rows in na_columns:
        df.loc[rows, column] = np.nan
    return df


def test_missing_values_raise_a_clear_error():
    # pgmpy's scoring function fails on a NaN with a LinAlgError raised several
    # frames down that says nothing about the data. fit() should say what is
    # wrong instead.
    with pytest.raises(ValueError, match='Missing values are not allowed'):
        bn.structure_learning.fit(_frame([('b', [0])]), methodtype='hc')


def test_error_names_the_columns_and_counts():
    with pytest.raises(ValueError) as raised:
        bn.structure_learning.fit(_frame([('a', [0, 7]), ('b', [1])]), methodtype='hc')

    message = str(raised.value)
    assert 'a (2)' in message
    assert 'b (1)' in message


def test_complete_data_still_fits():
    out = bn.structure_learning.fit(_frame(), methodtype='hc')
    assert 'model' in out
