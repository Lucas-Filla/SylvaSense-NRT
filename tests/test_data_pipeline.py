"""Runs without an Earth Engine account.  python -m pytest"""
import ee
import numpy as np
import pytest
from ee import apitestcase

from src import data_pipeline as dp


class TestEarthEngine(apitestcase.ApiTestCase):
    """Uses Earth Engine's own offline copy of its function list to check that our requests are well formed"""

    def test_change_image_builds(self):
        ee.data.computeValue = lambda _: 5 #pretend 5 images were found
        image = dp.get_change_image(dp.get_aoi(-63.9, -8.76, 256), ('2023-06-01', '2023-10-01'), ('2025-06-01', '2025-10-01'))
        text = image.addBands(dp.get_loss_year()).serialize()
        for expected in ('COPERNICUS/S2_SR_HARMONIZED', 'SCL', 'NDVI_after', 'lossyear', '2023-06-01', '2025-10-01'):
            assert expected in text

    def test_no_images_gives_clear_error(self):
        ee.data.computeValue = lambda _: 0
        with pytest.raises(ValueError, match="No usable"):
            dp.fetch(dp.get_aoi(-63.9, -8.76, 256), '2025-01-01', '2025-01-02')


class FakeImage:
    def select(self, bands):
        return bands


def test_download_stitches_tiles_in_place(monkeypatch):
    long, lat, size = -63.9, -8.76, 700
    truth = np.random.default_rng(0).integers(0, 9000, (2, size, size)).astype(np.int16)
    origin = dp.get_grid(long, lat, size)

    def fake_compute(params):
        grid = params['grid']
        w, h = grid['dimensions']['width'], grid['dimensions']['height']
        col = round((grid['affineTransform']['translateX'] - origin.c) / dp.PIXEL_DEG)
        row = round((origin.f - grid['affineTransform']['translateY']) / dp.PIXEL_DEG)
        return {b: truth[i, row:row+h, col:col+w] for i, b in enumerate(params['expression'])}

    monkeypatch.setattr(ee.data, 'computePixels', fake_compute)
    assert np.array_equal(dp.download(FakeImage(), ['a', 'b'], long, lat, size), truth)


def test_normalize_handles_ndvi_separately():
    raw = np.full((12, 4, 4), 2500)
    raw[5] = -5000 #NDVI_before
    out = dp.normalize(raw)
    assert out[0, 0, 0] == 0.5 and out[5, 0, 0] == -0.5
    assert np.allclose(dp.normalize(raw[None])[0], out)
