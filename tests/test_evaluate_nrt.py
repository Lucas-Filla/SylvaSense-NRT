import numpy as np

from evaluate_nrt import day_number, first_visible
from src.nrt import NEVER


def test_first_visible_ignores_drops_that_do_not_last():
    before = np.zeros((6, 1, 2), np.int16)
    before[3], before[4] = 3000, 1500 #moist forest
    images = np.repeat(before[None], 8, axis=0)
    images[3:, 4, 0, 0] = 3000 #pixel 0 dries out for good from pass 3
    images[2, 4, 0, 1] = 3000 #pixel 1 only looks dry once
    days = np.arange(8) * 5
    clear = np.ones((8, 1, 2), bool)
    assert first_visible(before, images, clear, days).tolist() == [[15, NEVER]]


def test_day_number_matches_glad():
    assert day_number(['2018-12-31', '2019-01-01', '2020-01-01']).tolist() == [0, 1, 366]
