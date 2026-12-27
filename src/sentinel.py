"""Finds and reads individual Sentinel-2 passes from the free public archive on AWS (no login needed)"""
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from src.data_pipeline import get_grid

SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
#the archive's names for B2, B3, B4, B8, B11
ASSETS = ['blue', 'green', 'red', 'nir', 'swir16']
#scene classification codes that count as a clear view: dark ground, plants, bare soil, water, unsure, snow
CLEAR = [2, 4, 5, 6, 7, 11]

os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '4')
os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '1')

pool = ThreadPoolExecutor(16)


def find_passes(long, lat, size, start, end, max_cloud=90):
    """Returns {date: [image tiles]} for every satellite pass over the square, oldest first"""
    grid = get_grid(long, lat, size)
    west, north = grid.c, grid.f
    body = {
        'collections': ['sentinel-2-l2a'],
        'bbox': [west, north + size * grid.e, west + size * grid.a, north],
        'datetime': f"{start}T00:00:00Z/{end}T23:59:59Z",
        'query': {'eo:cloud_cover': {'lt': max_cloud}},
        'limit': 100,
    }
    items = []
    while body:
        response = requests.post(SEARCH_URL, json=body, timeout=60)
        response.raise_for_status()
        page = response.json()
        items += page['features']
        body = next((link['body'] for link in page['links'] if link['rel'] == 'next'), None)

    passes = {}
    for item in items:
        passes.setdefault(item['properties']['datetime'][:10], []).append(item)
    return dict(sorted(passes.items()))


def read_band(url, long, lat, size, resampling=Resampling.bilinear):
    """Reads only the square we need out of a huge online image"""
    for attempt in range(4):
        try:
            with rasterio.open(f"/vsicurl/{url}") as src:
                with WarpedVRT(src, crs='EPSG:4326', transform=get_grid(long, lat, size),
                               width=size, height=size, resampling=resampling, nodata=0) as square:
                    return square.read(1)
        except rasterio.errors.RasterioError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def read_pass(tiles, long, lat, size):
    """One satellite pass as a (6, size, size) image (B2 B3 B4 B8 B11 NDVI) plus a mask of clear pixels"""
    bands = np.zeros((5, size, size), dtype=np.int16)
    clear = np.zeros((size, size), dtype=bool)
    classes = pool.map(lambda t: read_band(t['assets']['scl']['href'], long, lat, size, Resampling.nearest), tiles)

    for tile, scl in zip(tiles, list(classes)):
        use = np.isin(scl, CLEAR) & ~clear
        if use.mean() < 0.002: #nothing visible, so don't bother downloading the rest
            continue
        #images made since 2022 have 1000 added to every value unless the archive already took it off
        info = tile['properties']
        shifted = info.get('s2:processing_baseline', '0') >= '04' and not info.get('earthsearch:boa_offset_applied', True)
        layers = list(pool.map(lambda a: read_band(tile['assets'][a]['href'], long, lat, size), ASSETS))
        for i, layer in enumerate(layers):
            bands[i][use] = np.clip(layer[use].astype(int) - 1000 * shifted, 1, 16000)
        clear |= use & (layers[0] > 0)

    red, nir = bands[2].astype(np.float32), bands[3].astype(np.float32)
    ndvi = np.where(clear, (nir - red) / np.maximum(nir + red, 1) * 10000, 0).astype(np.int16)
    return np.concatenate([bands, ndvi[None]]), clear


def dry_season_composite(long, lat, size, year, count=9):
    """Cloud-free 'before' picture: the middle value of the clearest June-September passes"""
    passes = find_passes(long, lat, size, f"{year}-06-01", f"{year}-09-30", max_cloud=50)
    if not passes:
        raise ValueError(f"No clear dry-season images found for {year}.")
    clearest = sorted(passes, key=lambda d: min(t['properties']['eo:cloud_cover'] for t in passes[d]))[:count]
    images, masks = zip(*[read_pass(passes[d], long, lat, size) for d in clearest])
    stack = np.where(np.stack(masks)[:, None], np.stack(images).astype(np.float32), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore') #pixels that were never clear are handled by the mask
        middle = np.nanmedian(stack, axis=0)
    return np.nan_to_num(middle).astype(np.int16), ~np.isnan(middle[0])
