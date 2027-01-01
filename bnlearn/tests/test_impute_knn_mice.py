"""Tests for bn.impute.knn and bn.impute.mice."""
import numpy as np
import pandas as pd
import pytest

import bnlearn as bn


@pytest.mark.parametrize('index', [[5, 4, 3, 2, 1, 0], [0, 2, 3, 4, 6, 7], [1, 1, 2, 2, 3, 3], list('abcdef')])
@pytest.mark.parametrize('impute', [bn.impute.knn, bn.impute.mice])
def test_rows_stay_together_with_any_index(impute, index):
    df = pd.DataFrame({'age': [20, 21, np.nan, 60, 61, 62], 'group': ['young', 'young', 'young', 'old', None, 'old']})
    expected = impute(df.copy(), string_columns='group')
    assert expected['group'].tolist() == ['young', 'young', 'young', 'old', 'old', 'old']

    out = impute(df.set_axis(index), string_columns='group')
    assert out.index.tolist() == index
    pd.testing.assert_frame_equal(out.reset_index(drop=True), expected)


@pytest.mark.parametrize('string_columns', [None, 'group', ['group']])
@pytest.mark.parametrize('impute', [bn.impute.knn, bn.impute.mice])
def test_input_data_does_not_change(impute, string_columns):
    df = pd.DataFrame({'age': [20, 21, np.nan, 60, 61, 62], 'n': range(6), 'group': ['young', 'young', None, 'old', np.nan, 'old']})
    original = df.copy()
    out = impute(df, string_columns=string_columns)
    pd.testing.assert_frame_equal(df, original)
    assert out['group'].tolist() == ['young', 'young', 'young', 'old', 'old', 'old']


def test_many_similar_rows_without_category():
    """The 20 nearest rows of some rows have no category either."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame({'x': np.r_[rng.normal(0, 1, 100), rng.normal(50, 1, 30)], 'group': [None] * 95 + ['a'] * 5 + ['b'] * 30})
    out = bn.impute.knn(df, string_columns='group')
    assert out['group'].tolist() == ['a'] * 100 + ['b'] * 30


def test_column_without_any_category():
    df = pd.DataFrame({'x': [1.0, np.nan, 3.0], 'group': [None] * 3})
    out = bn.impute.knn(df, string_columns='group')
    assert out['group'].isna().all()
    assert out['x'].notna().all()
