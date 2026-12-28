"""Downloads the data behind the near-real-time model.  python -m src.nrt_dataset

Training squares: one dry-season 'before' picture, seven single 'after' photos, and Hansen labels.
Test squares: every usable pass from May to December 2026, plus dated GLAD alerts to check our dates against.
"""
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from src.data_pipeline import get_grid
from src.patterns import HANSEN_URL, hansen_tile
from src.sentinel import dry_season_composite, find_passes, read_pass

SIZE = 1280
FOLDER = "data/nrt"
GLAD_URL = "https://storage.googleapis.com/earthenginepartners-hansen/S2alert/{layer}/{tile}.tif"

TRAIN = {
    'porto_velho': (-64.01498, -8.53003),
    'uniao_bandeirantes': (-64.53, -9.54003),
    'buritis': (-63.71502, -10.09502),
    'cujubim': (-62.36003, -9.47498),
    'extrema': (-66.13003, -9.66502),
    'apui': (-59.77502, -6.97003),
    'matupi': (-61.32003, -8.06498),
    'novo_progresso': (-55.60997, -7.26498),
    'castelo_dos_sonhos': (-54.87003, -8.43498),
    'sao_felix_do_xingu': (-52.52997, -7.02997),
    'uruara': (-53.50003, -3.60502),
    'colniza': (-59.45997, -9.17003),
}
VAL = {
    'anapu': (-51.08502, -3.58498),
    'vista_alegre': (-65.96997, -9.55502),
    'moraes_almeida': (-55.40003, -6.22),
}
#Regions the model never trains on. The detection threshold is chosen on the first group and scored on the second
CHOOSE = {
    'machadinho': (-61.86502, -9.55498),
    'jacareacanga': (-57.71498, -6.27003),
    'pacaja': (-50.71498, -4.06997),
}
TEST = {
    'aripuana': (-60.52997, -10.07003),
    'labrea_sul': (-66.78502, -8.92003),
    'boca_do_acre': (-67.4, -8.97997),
}


def read_hansen(layer, long, lat):
    """A Hansen layer on our pixel grid. Squares can touch more than one Hansen tile"""
    grid = get_grid(long, lat, SIZE)
    corners = [grid.c, grid.c + SIZE * grid.a], [grid.f, grid.f + SIZE * grid.e]
    result = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for name in {hansen_tile(x, y)[0] for x in corners[0] for y in corners[1]}:
        with rasterio.open("/vsicurl/" + HANSEN_URL.format(layer=layer, tile=name)) as src:
            #no nodata value here: 0 means "no loss", and setting one would turn those zeros into ones
            with WarpedVRT(src, crs='EPSG:4326', transform=grid, width=SIZE, height=SIZE, resampling=Resampling.nearest) as square:
                result = np.maximum(result, square.read(1))
    return result


def read_glad(layer, long, lat):
    """A layer of the GLAD Sentinel-2 alerts: 'alert' is confidence (1-4), 'alertDate' is days since 2018-12-31"""
    _, west, north = hansen_tile(long, lat)
    ns = lambda y: f"{abs(y):02d}{'N' if y >= 0 else 'S'}"
    ew = lambda x: f"{abs(x):03d}{'W' if x < 0 else 'E'}"
    name = f"{ew(west)}_{ns(north - 10)}_{ew(west + 10)}_{ns(north)}"
    grid = get_grid(long, lat, SIZE)
    with rasterio.open("/vsicurl/" + GLAD_URL.format(layer=layer, tile=name)) as src:
        box = grid.c, grid.f + SIZE * grid.e, grid.c + SIZE * grid.a, grid.f
        window = from_bounds(*box, src.transform).round_offsets().round_lengths()
        return src.read(1, window=window, out_shape=(SIZE, SIZE), resampling=Resampling.nearest)


def build_train_site(name, long, lat, photos=7):
    before, valid = dry_season_composite(long, lat, SIZE, 2023)
    passes = find_passes(long, lat, SIZE, '2025-06-01', '2025-09-30', max_cloud=85)
    images, masks = [], []
    for day in np.random.default_rng(0).permutation(list(passes)):
        image, clear = read_pass(passes[day], long, lat, SIZE)
        if clear.mean() > .45: #some cloud is good practice, since live photos have it too
            images.append(image)
            masks.append(clear)
        if len(images) == photos:
            break
    #separate .npy files, so training can read small pieces without loading everything into memory
    np.save(f"{FOLDER}/{name}_images.npy", np.stack(images))
    np.save(f"{FOLDER}/{name}_clear.npy", np.stack(masks))
    np.savez_compressed(f"{FOLDER}/{name}.npz", before=before, valid=valid, loss_year=read_hansen('lossyear', long, lat))


def build_test_site(name, long, lat):
    before, valid = dry_season_composite(long, lat, SIZE, 2025)
    passes = find_passes(long, lat, SIZE, '2026-05-10', '2026-12-27', max_cloud=92)
    images, masks, dates = [], [], []
    for day, tiles in passes.items():
        image, clear = read_pass(tiles, long, lat, SIZE)
        if clear.mean() > .05:
            images.append(image)
            masks.append(clear)
            dates.append(day)
    np.save(f"{FOLDER}/{name}_images.npy", np.stack(images))
    np.save(f"{FOLDER}/{name}_clear.npy", np.stack(masks))
    np.savez_compressed(f"{FOLDER}/{name}.npz", before=before, valid=valid, dates=dates,
                        loss_year=read_hansen('lossyear', long, lat), treecover=read_hansen('treecover2000', long, lat),
                        alert=read_glad('alert', long, lat), alert_date=read_glad('alertDate', long, lat))


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    for build, sites in ((build_train_site, TRAIN | VAL), (build_test_site, CHOOSE | TEST)):
        for name, spot in sites.items():
            #the .npz is written last, so if it exists the site finished
            if os.path.exists(f"{FOLDER}/{name}.npz"):
                print(f"{name}: already done")
                continue
            print(f"{name}...", end=" ", flush=True)
            build(name, *spot)
            print("done")
