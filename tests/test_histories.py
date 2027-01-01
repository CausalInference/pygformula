import numpy as np
import pandas as pd
import pytest

from pygformula.parametric_gformula.histories import ave_last3, update_precoded_history


def history_terms(ids):
    """Two individuals with known covariate histories, labelled with the given ids."""
    values = np.array([[1., 3., 8., 4.], [10., 30., 80., 40.]])
    pool = pd.DataFrame({'id': np.repeat(ids, 4), 't0': np.tile(range(4), 2), 'L': values.ravel()})
    cov_hist = {'L': {'lagged': [[], []], 'cumavg': ['cumavg_L'], 'lagavg': [['lag_cumavg1_L'], [1]]}}
    update_precoded_history(pool, ['L'], cov_hist, ['normal'], 't0', 'id', False, False, None)
    for t in range(4):
        ave_last3(pool, 'L', 't0', t, 'id')
    return pool


@pytest.mark.parametrize('ids', [[1, 2], [2, 1], ['P9', 'P10']])
def test_history_terms_stay_with_their_individual(ids):
    pool = history_terms(ids)
    np.testing.assert_allclose(pool['cumavg_L'], [1, 2, 4, 4, 10, 20, 40, 40])
    np.testing.assert_allclose(pool['lag_cumavg1_L'], [0, 1, 2, 4, 0, 10, 20, 40])
    np.testing.assert_allclose(pool['ave_last3_L'], [1, 2, 4, 5, 10, 20, 40, 50])
