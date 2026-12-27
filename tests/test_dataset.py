import numpy as np

from src import data_pipeline as dp
from src.generate_dataset import IGNORE, PATCH, SITE_SIZE, SITES, make_labels, slice_into_patches


def test_labels():
    loss_year = np.array([[0, 5, 23, 24, 25, 24]])
    valid = np.array([[1, 1, 1, 1, 1, 0]])
    #old clearing (2005) is background, unsure years and cloudy pixels are ignored
    assert make_labels(loss_year, valid).tolist() == [[0, 0, IGNORE, 1, IGNORE, IGNORE]]


def test_patches():
    array = np.arange(2 * 512 * 512).reshape(2, 512, 512)
    patches = slice_into_patches(array)
    assert patches.shape == (4, 2, PATCH, PATCH)
    assert np.array_equal(patches[1], array[:, :256, 256:])


def test_regions_never_overlap():
    #each site can land anywhere in a 5x5 grid of squares around its center
    reach = SITE_SIZE * dp.PIXEL_DEG * 5
    centers = [c for sites in SITES.values() for c in sites.values()]
    for i, a in enumerate(centers):
        for b in centers[i+1:]:
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) > reach
