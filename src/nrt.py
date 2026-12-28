"""Near-real-time detection: checks each satellite pass in order and confirms loss once two clear views in a row agree"""
from datetime import timedelta

import numpy as np
from rasterio.features import geometry_mask
from shapely.geometry import shape

from src.patterns import straightness
from src.predict import find_clearings, predict
from src.sentinel import dry_season_composite, find_passes, read_pass

#Two views in a row filters out leftover cloud and haze, which rarely hits the same spot twice
VIEWS_NEEDED = 2
NEVER = -1


def confirm(probabilities, clear, threshold, views=VIEWS_NEEDED):
    """Replays the passes in order.

    Returns two (H, W) arrays of pass numbers:
    confirmed: the pass that confirmed forest loss, or NEVER
    intact: the last clear pass that still showed forest before that, or NEVER
    """
    streak = np.zeros(clear.shape[1:], dtype=int)
    confirmed = np.full(clear.shape[1:], NEVER)
    intact = np.full(clear.shape[1:], NEVER)
    for i, (probability, visible) in enumerate(zip(probabilities, clear)):
        hit = visible & (probability > threshold)
        waiting = confirmed == NEVER
        intact[waiting & visible & ~hit] = i
        streak = np.where(visible, np.where(hit, streak + 1, 0), streak) #clouds neither add to nor break a streak
        confirmed[waiting & visible & (streak >= views)] = i
    return confirmed, intact


def scan(model, long, lat, size, end, days=90, progress=None):
    """Runs the U-Net on every pass in the last `days` days"""
    before, valid = dry_season_composite(long, lat, size, end.year - 1)
    passes = find_passes(long, lat, size, end - timedelta(days=days), end)

    dates, clear, probabilities = [], [], []
    latest, latest_clear = np.zeros_like(before), np.zeros(valid.shape, dtype=bool)
    for i, (day, tiles) in enumerate(passes.items()):
        image, visible = read_pass(tiles, long, lat, size)
        if progress:
            progress((i + 1) / len(passes), day)
        if visible.mean() < 0.05:
            continue
        dates.append(day)
        clear.append(visible & valid)
        probabilities.append(predict(model, np.concatenate([before, image]), window=512, stride=384, batch_size=1))
        latest[:, visible] = image[:, visible] #newest clear view of every pixel
        latest_clear |= visible
    if len(dates) < VIEWS_NEEDED:
        raise ValueError("Too cloudy: fewer than two usable satellite passes. Try more days.")
    #loss only counts where there was forest to lose
    forest = valid & (before[5] > 7000)
    return {'before': before, 'after': latest, 'visible': latest_clear & valid, 'forest': forest,
            'dates': dates, 'clear': np.stack(clear), 'probabilities': np.stack(probabilities)}


def list_clearings(result, threshold, transform, lat, min_hectares=0.5):
    """Separate clearings with their size, shape, and when the loss happened. Newest first"""
    confirmed, intact = confirm(result['probabilities'], result['clear'], threshold)
    mask = (confirmed != NEVER) & result['forest']
    clearings = find_clearings(mask, transform, lat, min_hectares)
    for clearing in clearings:
        inside = geometry_mask([clearing['geometry']], mask.shape, transform, invert=True) & mask
        seen = intact[inside]
        #if most of it was never seen as forest, it was already gone when the scan window opened
        clearing['new'] = bool((seen != NEVER).mean() > .5)
        clearing['last_forest'] = result['dates'][int(np.median(seen[seen != NEVER]))] if clearing['new'] else None
        clearing['confirmed'] = result['dates'][int(np.median(confirmed[inside]))]
        clearing['straightness'] = straightness(shape(clearing['geometry']))
    return sorted(clearings, key=lambda c: (c['new'], c['confirmed'], c['hectares']), reverse=True)
