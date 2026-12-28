import numpy as np
import pytest

from src import nrt
from src.data_pipeline import get_grid


def replay(hits, clear):
    p, c = np.array(hits, float)[:, None, None], np.array(clear, bool)[:, None, None]
    confirmed, intact = nrt.confirm(p, c, .5)
    return confirmed[0, 0], intact[0, 0]


def test_two_clear_views_must_agree():
    assert replay([0, 1, 1, 1], [1, 1, 1, 1]) == (2, 0)
    assert replay([0, 1, 0, 0], [1, 1, 1, 1]) == (nrt.NEVER, 3) #one-off haze is ignored
    assert replay([0, 1, 0, 1, 1], [1, 1, 0, 0, 1]) == (4, 0) #clouds in between don't break the streak
    assert replay([1, 1, 1], [1, 1, 1]) == (1, nrt.NEVER) #already gone when the scan started


def test_clearings_get_dates():
    size, days = 100, ['2026-07-01', '2026-07-06', '2026-07-11', '2026-07-16']
    p = np.zeros((4, size, size))
    p[2:, 10:30, 10:40] = 1 #cleared between pass 1 and 2
    p[:, 60:80, 60:80] = 1 #gone all along
    result = {'probabilities': p, 'clear': np.ones_like(p, bool), 'forest': np.ones((size, size), bool), 'dates': days}
    new, old = nrt.list_clearings(result, .5, get_grid(-63.9, -8.76, size), -8.76)
    assert new['new'] and new['last_forest'] == '2026-07-06' and new['confirmed'] == '2026-07-16'
    assert new['hectares'] == pytest.approx(5.93, abs=.05) and new['straightness'] == pytest.approx(1)
    assert not old['new'] and old['last_forest'] is None
