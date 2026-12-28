"""Replays 2026 pass by pass, as if it were live, and measures how fast and how accurately forest loss is confirmed"""
import argparse
import os

import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, find_objects, label

from src.nrt import NEVER, confirm
from src.nrt_dataset import CHOOSE, FOLDER, TEST
from src.predict import WEIGHTS, load_model, predict

SQUARE = np.ones((3, 3))


def day_number(dates):
    """Days since 2018-12-31, the same way GLAD counts"""
    return (np.array(dates, dtype='datetime64[D]') - np.datetime64('2018-12-31')).astype(int)


def moisture(image):
    nir, swir = image[3].astype(np.float32), image[4].astype(np.float32)
    return (nir - swir) / (nir + swir + 1)


def first_visible(before, images, clear, days):
    """When loss really became visible, using hindsight: the first clear view of a moisture drop that then lasted.
    Doesn't use the model, so it's a fair thing to compare the model against"""
    dry = np.stack([moisture(before) - moisture(image) > .18 for image in images]) & clear
    later_dry = np.cumsum(dry[::-1], axis=0)[::-1]
    later_views = np.cumsum(clear[::-1], axis=0)[::-1]
    lasting = dry & (later_views >= 4) & (later_dry >= .8 * later_views)
    return np.where(lasting.any(axis=0), days[lasting.argmax(axis=0)], NEVER)


def evaluate(sites, model, threshold):
    methods = {'NDVI drop, 2 views': 2, 'U-Net, 1 view': 1, 'U-Net, 2 views': 2, 'U-Net, 3 views': 3}
    delays, area = {m: [] for m in methods}, {m: np.zeros(2) for m in methods}
    for name in sites:
        site = np.load(f"{FOLDER}/{name}.npz")
        images = np.load(f"{FOLDER}/{name}_images.npy", mmap_mode='r')
        clear = np.load(f"{FOLDER}/{name}_clear.npy")
        before, days = site['before'], day_number(site['dates'])
        start, end, last = day_number(['2026-05-20', '2026-11-10', '2026-11-25'])

        #a real clearing: forest in 2025, a confident GLAD alert, and a moisture drop that lasted
        visible = first_visible(before, images, clear, days)
        forest = (site['treecover'] >= 30) & (site['loss_year'] == 0) & site['valid'] & (before[5] > 7000)
        alert_date = site['alert_date'].astype(int)
        alerted = (site['alert'] >= 3) & (alert_date >= start) & (alert_date <= end)
        real = binary_opening(forest & alerted & (visible > days[2]) & (visible <= end), SQUARE)
        events, _ = label(real)
        #for false alarms, any alert or lasting drop counts as backing it up, give or take 20m
        backed_up = binary_dilation(((site['alert'] >= 2) & (alert_date >= day_number('2025-08-01'))) | (visible != NEVER), iterations=2)

        print(f"{name}: running the model on {len(images)} passes")
        unet = np.stack([predict(model, np.concatenate([before, image]), 512, 384, 1) for image in images])
        ndvi = np.stack([(before[5].astype(int) - image[5]) > 2000 for image in images]).astype(np.float32)

        for method, views in methods.items():
            scored, cutoff = (unet, threshold) if method.startswith('U-Net') else (ndvi, .5)
            passes, _ = confirm(scored, clear, cutoff, views)
            confirmed = np.where(passes == NEVER, 9999, days[passes])
            confirmed[~binary_opening(passes != NEVER, SQUARE)] = 9999
            flagged = (confirmed <= last) & forest
            area[method] += [(flagged & backed_up).sum(), flagged.sum()]
            for i, box in enumerate(find_objects(events)):
                event = events[box] == i + 1
                if event.sum() < 50: #under half a hectare
                    continue
                #an event is caught on the day 30% of it is confirmed
                caught = np.sort(confirmed[box][event])[int(.3 * event.sum())]
                delays[method].append(caught - np.median(visible[box][event]) if caught < 9999 else np.inf)

    lines = ["| Method | Clearings caught | Typical delay | Within 15 days | Flagged area that was real |", "|---|---|---|---|---|"]
    for method in methods:
        d = np.array(delays[method])
        found = np.isfinite(d)
        lines.append(f"| {method} | {found.sum()} of {len(d)} | {np.median(d[found]):.0f} days | {(d <= 15).mean():.0%} | {area[method][0] / area[method][1]:.0%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=WEIGHTS)
    parser.add_argument('--choose', type=float, help="try a threshold on the 3 regions used for choosing it")
    args = parser.parse_args()

    model, threshold = load_model(args.weights)
    if args.choose:
        print(evaluate(CHOOSE, model, args.choose))
    else:
        table = evaluate(TEST, model, threshold)
        print("\n" + table)
        os.makedirs("results", exist_ok=True)
        with open("results/nrt_metrics.md", "w") as f:
            f.write(table + "\n")
        print("\nSaved to results/nrt_metrics.md")
