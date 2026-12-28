import numpy as np
import pytest
from shapely.geometry import box

from src import patterns


def test_fishbone():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:450, :450]
    wobble = np.repeat(np.repeat(rng.uniform(-6, 6, (45, 45)), 10, 0), 10, 1)
    ribs = ((np.abs((y + wobble) % 40 - 20) < 9) & (np.abs(x - 225) < 190)) | (np.abs(x - 225) < 6)
    assert patterns.is_fishbone(ribs.astype(np.float32))
    assert patterns.fishbone_score(np.zeros((450, 450), np.float32)) == 0 #untouched forest


@pytest.mark.parametrize("angle", [0, 10, 37, 90])
def test_one_straight_edge_is_not_a_fishbone(angle):
    y, x = np.mgrid[:450, :450] - 225
    t = np.radians(angle)
    cleared = (x * np.cos(t) + y * np.sin(t) > 0).astype(np.float32)
    assert patterns.fishbone_score(cleared) < .3

def test_hansen_tile_names():
    assert patterns.hansen_tile(-63.9, -8.76)[0] == '00N_070W'
    assert patterns.hansen_tile(-59.2, -10.4)[0] == '10S_060W'
    assert patterns.hansen_tile(-60.4, 1.2)[0] == '10N_070W'


def test_straightness():
    assert patterns.straightness(box(0, 0, 3, 1)) == pytest.approx(1)
    assert patterns.straightness(box(0, 0, 10, 1).union(box(0, 0, 1, 10))) < .7
