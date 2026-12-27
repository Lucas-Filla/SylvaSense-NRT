import numpy as np
import pytest
import torch

from src import data_pipeline as dp
from src.metrics import IGNORE, best_threshold, confusion, scores
from src.predict import find_clearings, pixel_hectares, predict


def test_metrics():
    target = np.array([1, 1, 0, 0, IGNORE])
    pred = np.array([1, 0, 1, 0, 1])
    assert confusion(pred, target).tolist() == [1, 1, 1, 1]
    result = scores([1, 1, 1, 1])
    assert result['miou'] == pytest.approx(1 / 3) and result['precision'] == 0.5
    assert best_threshold(np.array([.9, .8, .2, .1]), np.array([1, 1, 0, 0]), np.array([.05, .5, .85])) == 0.5


@pytest.mark.parametrize("shape", [(100, 90), (256, 256), (300, 513)])
def test_sliding_window_covers_everything(shape):
    class PassThrough(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x[:, :1]

    raw = np.random.default_rng(0).integers(0, 5000, (12, *shape))
    expected = 1 / (1 + np.exp(-dp.normalize(raw)[0]))
    assert np.allclose(predict(PassThrough(), raw), expected, atol=1e-5)


def test_find_clearings():
    transform = dp.get_grid(-63.9, -8.76, 200)
    mask = np.zeros((200, 200), bool)
    mask[10:30, 10:60] = True #1000 pixels
    mask[100:110, 100:110] = True #100 pixels
    mask[150, 150] = True #speck
    clearings = find_clearings(mask, transform, -8.76)
    assert len(clearings) == 2
    assert clearings[0]['hectares'] == pytest.approx(1000 * pixel_hectares(transform, -8.76), rel=1e-4)
    assert clearings[0]['hectares'] == pytest.approx(10 * np.cos(np.radians(8.76)), rel=0.01)
    assert -63.91 < clearings[0]['longitude'] < -63.9 and -8.76 < clearings[0]['latitude'] < -8.75
