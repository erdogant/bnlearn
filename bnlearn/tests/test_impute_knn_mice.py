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
