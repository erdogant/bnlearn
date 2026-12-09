"""Tests for missing-value handling in structure_learning.fit."""

import numpy as np
import pandas as pd
import pytest

import bnlearn as bn


def _frame(with_missing):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        'a': rng.integers(0, 2, 50),
        'b': rng.integers(0, 3, 50),
        'c': rng.integers(0, 2, 50),
    })
    if with_missing:
        df.loc[0, 'b'] = np.nan
    return df


def test_missing_values_raise_a_clear_error():
    # The bundled titanic example has missing values in Age (177), Cabin (687)
    # and Embarked (2). Before the guard, fit() raised numpy.linalg.LinAlgError
    # ("Array must not contain infs or NaNs") from inside pgmpy's scoring
    # function, which says nothing about the data.
    with pytest.raises(ValueError, match='Missing values are not allowed'):
        bn.structure_learning.fit(bn.example('titanic'), methodtype='hc')


def test_error_names_the_affected_columns():
    with pytest.raises(ValueError, match=r'b \(1\)'):
        bn.structure_learning.fit(_frame(with_missing=True), methodtype='hc')


def test_complete_data_still_fits():
    df = _frame(with_missing=False)
    out = bn.structure_learning.fit(df, methodtype='hc')
    assert 'model' in out
