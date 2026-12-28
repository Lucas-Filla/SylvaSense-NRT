import numpy as np
import pytest

from src import sentinel


def test_read_pass_merges_tiles_and_hides_clouds(monkeypatch):
    def fake_read(url, long, lat, size, resampling=None):
        tile, asset = url.split('/')
        if asset == 'scl':
            return np.full((size, size), 4 if tile == 'good' else 9) #9 = cloud
        return np.full((size, size), {'nir': 4000, 'red': 1300}.get(asset, 1500))

    def tile(name, offset_removed):
        assets = {a: {'href': f'{name}/{a}'} for a in sentinel.ASSETS + ['scl']}
        return {'assets': assets, 'properties': {'s2:processing_baseline': '05.11', 'earthsearch:boa_offset_applied': offset_removed}}

    monkeypatch.setattr(sentinel, 'read_band', fake_read)
    image, clear = sentinel.read_pass([tile('cloudy', True), tile('good', False)], -63.9, -8.76, 8)
    assert clear.all() and image[2, 0, 0] == 300 and image[3, 0, 0] == 3000
    assert image[5, 0, 0] == pytest.approx(8181, abs=1)
    assert not sentinel.read_pass([tile('cloudy', True)], -63.9, -8.76, 8)[1].any()
