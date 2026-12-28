import os
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
from dotenv import load_dotenv
from rasterio.transform import from_origin

#the 6 bands pulled from each date
BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'NDVI']
#the U-Net sees the same 6 bands twice: before, then after
U_NET_BANDS = [f"{b}_before" for b in BANDS] + [f"{b}_after" for b in BANDS]

HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"

#Size of a 10m Sentinel-2 pixel in degrees
PIXEL_DEG = 10 / 111319.49
#Each request to GEE is capped at 48MB, so big areas get downloaded as tiles this wide
TILE = 512


def init_ee():
    """Connects to Earth Engine with the project id stored in .env"""
    load_dotenv()
    project_id = os.getenv("EE_PROJECT_ID")
    if not project_id:
        raise RuntimeError("EE_PROJECT_ID is not set. Add it to a .env file in the project root.")
    ee.Initialize(project=project_id)


def get_grid(long, lat, size):
    """Pixel grid of size x size centered on a point. Used for every download so images and labels line up exactly"""
    half = size * PIXEL_DEG / 2
    return from_origin(long - half, lat + half, PIXEL_DEG, PIXEL_DEG)


def get_aoi(long, lat, size):
    """The same square as get_grid, as an Earth Engine geometry"""
    half = size * PIXEL_DEG / 2
    return ee.Geometry.Rectangle([long - half, lat - half, long + half, lat + half], 'EPSG:4326', False)


# Calculate the NDVI (B8 = NIR, B4 = red from Sentinel-2). Scaled by 10000 to match the other bands
def add_ndvi(image):
    ndvi = image.normalizedDifference(['B8', 'B4']).multiply(10000).rename('NDVI')
    return image.addBands(ndvi)


def mask_clouds(image):
    """Drops cloud and shadow pixels using Sentinel-2's scene classification band"""
    scl = image.select('SCL')
    #1 = saturated, 3 = cloud shadow, 8/9 = cloud, 10 = cirrus
    clear = scl.neq(1).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
    return image.updateMask(clear)


def get_collection(aoi, start, end):
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(start, end)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60)))


def fetch(aoi, start, end):
    """Cloud-free median composite of the 6 bands"""
    collection = get_collection(aoi, start, end)
    if collection.size().getInfo() == 0:
        raise ValueError(f"No usable Sentinel-2 images between {start} and {end}. Try a longer window.")
    return collection.map(mask_clouds).map(add_ndvi).select(BANDS).median()


def get_change_image(aoi, before, after):
    """Stacks before and after composites (each a (start, end) pair) plus a VALID band: 1 where both had a clear view"""
    before_img = fetch(aoi, *before)
    after_img = fetch(aoi, *after)
    valid = before_img.mask().And(after_img.mask()).reduce(ee.Reducer.min()).rename('VALID')
    stacked = (before_img.rename([f"{b}_before" for b in BANDS])
               .addBands(after_img.rename([f"{b}_after" for b in BANDS])))
    return stacked.unmask(0).addBands(valid.unmask(0)).toInt16()


def get_loss_year():
    """Hansen year of forest loss: 0 = no loss, 24 = lost in 2024, etc."""
    return ee.Image(HANSEN).select('lossyear').unmask(0).rename('LOSSYEAR').toInt16()


def download(image, bands, long, lat, size):
    """Downloads a square from Earth Engine tile by tile and returns a (bands, size, size) array"""
    transform = get_grid(long, lat, size)
    out = np.zeros((len(bands), size, size), dtype=np.int16)

    def get_tile(corner):
        row, col = corner
        h, w = min(TILE, size - row), min(TILE, size - col)
        x, y = transform.c + col * PIXEL_DEG, transform.f - row * PIXEL_DEG
        tile = ee.data.computePixels({
            'expression': image.select(bands),
            'fileFormat': 'NUMPY_NDARRAY',
            'grid': {
                'dimensions': {'width': w, 'height': h},
                'affineTransform': {
                    'scaleX': PIXEL_DEG, 'shearX': 0, 'translateX': x,
                    'shearY': 0, 'scaleY': -PIXEL_DEG, 'translateY': y
                },
                'crsCode': 'EPSG:4326'
            }
        })
        for i, band in enumerate(bands):
            out[i, row:row+h, col:col+w] = tile[band]

    corners = [(r, c) for r in range(0, size, TILE) for c in range(0, size, TILE)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get_tile, corners)) #list() so any tile's error gets raised here
    return out


def normalize(x):
    """Raw GEE integers -> small floats. Training and the live app both go through here so they always match"""
    x = np.asarray(x, dtype=np.float32)
    out = np.clip(x / 5000.0, 0, 1) #reflectance
    for i, band in enumerate(U_NET_BANDS):
        if band.startswith('NDVI'):
            out[..., i, :, :] = np.clip(x[..., i, :, :] / 10000.0, -1, 1)
    return out
