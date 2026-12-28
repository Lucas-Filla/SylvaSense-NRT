"""Looks at the wider area around a clearing for the fishbone pattern: many cleared strips, side by side, evenly spaced"""
import json
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

HANSEN_URL = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/Hansen_GFC-2025-v1.13_{layer}_{tile}.tif"
CELL = 0.001 #degrees, about 111m
CELL_KM = 0.111
AREA = 450 #cells across, about 50km
SPACING_KM = (2.5, 7) #how far apart fishbone roads are
WINDOWS = (112, 160, 224) #the pattern often fills only part of the area, so look through several window sizes

with open(os.path.join(os.path.dirname(__file__), "fishbone_model.json")) as f:
    MODEL = json.load(f)


def hansen_tile(long, lat):
    """Hansen maps come in 10 degree tiles named after their top left corner, like 00N_070W"""
    west, north = int(np.floor(long / 10) * 10), int(np.ceil(lat / 10) * 10)
    return f"{abs(north):02d}{'N' if north >= 0 else 'S'}_{abs(west):03d}{'W' if west < 0 else 'E'}", west, north


def cleared_map(long, lat):
    """How much of each 111m cell is not forest (0 to 1), for the 50km around a point"""
    west, north = long - AREA * CELL / 2, lat + AREA * CELL / 2
    cleared = np.zeros((AREA, AREA), dtype=np.float32)
    rows, cols = north - (np.arange(AREA) + .5) * CELL, west + (np.arange(AREA) + .5) * CELL
    corners = {hansen_tile(x, y) for x in (cols[0], cols[-1]) for y in (rows[0], rows[-1])}
    for name, tile_west, tile_north in corners: #the area can cross into a neighboring tile
        r = np.where((rows < tile_north) & (rows > tile_north - 10))[0]
        c = np.where((cols > tile_west) & (cols < tile_west + 10))[0]
        box = (west + c[0] * CELL, north - (r[-1] + 1) * CELL, west + (c[-1] + 1) * CELL, north - r[0] * CELL)
        layers = {}
        for layer in ('treecover2000', 'lossyear', 'datamask'):
            with rasterio.open("/vsicurl/" + HANSEN_URL.format(layer=layer, tile=name)) as src:
                window = from_bounds(*box, src.transform).round_offsets().round_lengths()
                layers[layer] = src.read(1, window=window, out_shape=(len(r) * 4, len(c) * 4), resampling=Resampling.nearest)
        gone = (layers['datamask'] == 1) & ((layers['treecover2000'] < 30) | (layers['lossyear'] > 0))
        cleared[np.ix_(r, c)] = gone.reshape(len(r), 4, len(c), 4).mean(axis=(1, 3))
    return cleared


def find_direction(window):
    """Uses a 2D Fourier transform to find the strongest repeating stripes: (strength, share, spacing in km, angle)"""
    n = len(window)
    if not .04 < window.mean() < .93: #all forest or all cleared
        return None
    freq = np.fft.fftshift(np.fft.fftfreq(n, CELL_KM))
    fx, fy = np.meshgrid(freq, freq)
    radius, angle = np.hypot(fx, fy), np.degrees(np.arctan2(fy, fx)) % 180

    low, high = SPACING_KM
    x = window - gaussian_filter(window, high / CELL_KM / 2.2)
    x = x / (x.std() + .05) * np.outer(np.hanning(n), np.hanning(n))
    power = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2

    band = (radius > 1 / high) & (radius < 1 / low)
    best = np.unravel_index(np.where(band, gaussian_filter(power, .8) * radius, 0).argmax(), power.shape)
    turn = np.abs((angle - angle[best] + 90) % 180 - 90)
    off = np.abs(radius - radius[best])
    peak, ring = (turn <= 8) & (off < .05), (turn > 25) & (off < .065)
    strength = power[peak].mean() / (power[ring].mean() + 1e-9)
    share = power[peak].sum() / (power[(radius > .08) & (radius < 1)].sum() + 1e-9)
    return strength, share, 1 / radius[best], (angle[best] + 90) % 180


def count_strips(window, angle, spacing):
    """Averages the window along the stripes, then counts evenly spaced cleared strips: (count, how distinct they are)"""
    n, center = len(window), (len(window) - 1) / 2
    t = np.radians(angle)
    across, along = np.arange(-n * .42, n * .42), np.arange(-n * .28, n * .28, 2)
    x = center + np.add.outer(-across * np.sin(t), along * np.cos(t))
    y = center + np.add.outer(across * np.cos(t), along * np.sin(t))
    step = spacing / CELL_KM
    profile = gaussian_filter1d(map_coordinates(window, [y, x], order=1).mean(axis=1), step * .08)
    peaks, info = find_peaks(profile, prominence=.1, distance=max(step * .6, 1))
    if len(peaks) < 3:
        return 0, 0.0
    longest = run = 0
    for gap in np.diff(peaks) / step:
        run = run + 1 if .7 < gap < 1.35 else 0
        longest = max(longest, run)
    return (longest + 1 if longest else 0), float(np.median(info['prominences']))


def fishbone_features(area):
    """Turns a map of cleared land into the 49 numbers the classifier looks at"""
    average = gaussian_filter(area, 20)
    spread = np.sqrt(gaussian_filter((area - average) ** 2, 20))
    evened = np.clip((area - average) / (spread + .08) * .2 + .5, 0, 1) #brings out faint stripes

    features = [area.mean()]
    for image in (area, evened):
        for n in WINDOWS:
            step, found, windows = (AREA - n) // 4, [], 0
            for r in range(0, AREA - n + 1, step):
                for c in range(0, AREA - n + 1, step):
                    window = image[r:r+n, c:c+n]
                    direction = find_direction(window)
                    if direction:
                        strength, share, spacing, angle = direction
                        strips, distinct = count_strips(window, angle, spacing)
                        found.append((np.log1p(strength), share, angle, strips >= 3, distinct))
            top3 = lambda values: sorted(list(values) + [0, 0, 0])[-3:]
            striped = top3(f[0] * f[3] for f in found)
            strength = top3(f[0] for f in found)
            angles = [f[2] for f in found if f[3]]
            agree = abs(np.mean(np.exp(2j * np.radians(angles)))) * min(len(angles), 12) / 12 if angles else 0
            features += [striped[-1], np.mean(striped), np.mean(top3(f[4] * f[3] for f in found)), strength[-1],
                         np.mean(strength), np.mean(top3(f[1] for f in found)), len(angles) / max(len(found), 1), agree]
    return np.array(features)


def fishbone_score(area):
    """0 to 1: how much a 450x450 map of cleared land looks like a fishbone"""
    features = fishbone_features(area)
    if features[7::8].max() == 0: #no window had 3 evenly spaced strips, so it can't be a fishbone
        return 0.0
    #limited to 3 so that one extreme number can't outvote all the others
    z = np.clip((features - MODEL['mean']) / MODEL['std'], -3, 3)
    return float(1 / (1 + np.exp(-(z @ np.array(MODEL['coef']) + MODEL['intercept']))))


def is_fishbone(area):
    return fishbone_score(area) > MODEL['threshold']


def straightness(polygon):
    """1 = a perfect rectangle. People clear in straight lines, while fire leaves ragged edges"""
    return polygon.area / polygon.minimum_rotated_rectangle.area
