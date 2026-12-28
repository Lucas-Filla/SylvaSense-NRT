"""Builds the training data: before/after Sentinel-2 images labeled with Hansen forest loss.

Run from the project root:  python -m src.generate_dataset
"""
import os

import ee
import numpy as np

from src.data_pipeline import PIXEL_DEG, U_NET_BANDS, download, get_aoi, get_change_image, get_loss_year, init_ee

#Loss during 2024 is invisible in the before image and visible in the after image
LABEL_YEAR = 24
BEFORE = ('2023-06-01', '2023-10-01')
AFTER = ('2025-06-01', '2025-10-01')
#Loss in these years may or may not show up in the images, so those pixels are left out of training and scoring
UNSURE_YEARS = (23, 25)
IGNORE = 255

PATCH = 256
SITE_SIZE = PATCH * 5 #12.8km across = 25 patches per site

#Regions along the Amazon's deforestation frontier (approximate centers).
#Whole regions are held out for val and test, so the model is scored on land it has never seen
SITES = {
    'train': {
        'porto_velho': (-63.90, -8.76),
        'uniao_bandeirantes': (-64.53, -9.77),
        'buritis': (-63.83, -10.21),
        'cujubim': (-62.59, -9.36),
        'extrema': (-66.36, -9.78),
        'apui': (-59.89, -7.20),
        'matupi': (-61.55, -7.95),
        'novo_progresso': (-55.38, -7.15),
        'castelo_dos_sonhos': (-55.10, -8.32),
        'sao_felix_do_xingu': (-52.30, -6.80),
        'uruara': (-53.73, -3.72),
        'colniza': (-59.23, -9.40),
    },
    'val': {
        'anapu': (-51.20, -3.47),
        'vista_alegre_do_abuna': (-65.74, -9.67),
        'moraes_almeida': (-55.63, -6.22),
    },
    'test': {
        'pacaja': (-50.60, -3.84),
        'boca_do_acre': (-67.40, -8.75),
        'machadinho': (-61.98, -9.44),
    },
}


def pick_square(long, lat):
    """Checks a 5x5 grid of squares around a region's center and returns the one with the most LABEL_YEAR loss"""
    step = SITE_SIZE * PIXEL_DEG
    centers = [(long + i * step, lat + j * step) for i in range(-2, 3) for j in range(-2, 3)]
    squares = ee.FeatureCollection([
        ee.Feature(get_aoi(x, y, SITE_SIZE), {'x': x, 'y': y}) for x, y in centers
    ])
    loss = get_loss_year().eq(LABEL_YEAR)
    scored = loss.reduceRegions(collection=squares, reducer=ee.Reducer.mean(), scale=90)
    best = scored.sort('mean', False).first().toDictionary(['x', 'y']).getInfo()
    return best['x'], best['y']


def make_labels(loss_year, valid):
    """1 = cleared in LABEL_YEAR, 0 = not, 255 = ignore"""
    labels = (loss_year == LABEL_YEAR).astype(np.uint8)
    labels[np.isin(loss_year, UNSURE_YEARS) | (valid == 0)] = IGNORE
    return labels


def slice_into_patches(array, patch_size=PATCH):
    """Slices a (channels, height, width) array into (n, channels, patch_size, patch_size)"""
    _, height, width = array.shape
    return np.stack([
        array[:, y:y+patch_size, x:x+patch_size]
        for y in range(0, height - patch_size + 1, patch_size)
        for x in range(0, width - patch_size + 1, patch_size)
    ])


def build_site(name, long, lat):
    """Downloads one site. Finished sites are saved, so rerunning after a crash picks up where it stopped"""
    path = f"data/sites/{name}.npz"
    if os.path.exists(path):
        saved = np.load(path)
        return saved['X'], saved['y']

    long, lat = pick_square(long, lat)
    aoi = get_aoi(long, lat, SITE_SIZE)
    image = get_change_image(aoi, BEFORE, AFTER).addBands(get_loss_year())
    raw = download(image, U_NET_BANDS + ['VALID', 'LOSSYEAR'], long, lat, SITE_SIZE)

    X = slice_into_patches(raw[:-2])
    y = slice_into_patches(make_labels(raw[-1:], raw[-2:-1]))
    np.savez_compressed(path, X=X, y=y)
    return X, y


if __name__ == "__main__":
    init_ee()
    os.makedirs("data/sites", exist_ok=True)

    for split, sites in SITES.items():
        all_X, all_y = [], []
        for name, (long, lat) in sites.items():
            print(f"[{split}] {name}...", end=" ", flush=True)
            X, y = build_site(name, long, lat)
            print(f"{len(X)} patches | {(y == 1).mean():.2%} deforested | {(y == IGNORE).mean():.2%} ignored")
            all_X.append(X)
            all_y.append(y)

        np.save(f"data/X_{split}.npy", np.concatenate(all_X))
        np.save(f"data/y_{split}.npy", np.concatenate(all_y))
        print(f"Saved data/X_{split}.npy and data/y_{split}.npy\n")
