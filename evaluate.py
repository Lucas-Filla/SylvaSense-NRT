"""Answers the research question: how does the U-Net compare to simple change detection on regions it has never seen?"""
import json
import os

import numpy as np
from torch.utils.data import DataLoader

from src.data_pipeline import U_NET_BANDS, normalize
from src.metrics import best_threshold, confusion, scores
from src.predict import get_device, load_model
from train import ChangeDataset, predict_all


def rgb_change(x):
    """Traditional RGB method: how far each pixel's color moved between the two dates"""
    before = [U_NET_BANDS.index(f"{b}_before") for b in ('B4', 'B3', 'B2')]
    after = [U_NET_BANDS.index(f"{b}_after") for b in ('B4', 'B3', 'B2')]
    return np.sqrt(((x[:, after] - x[:, before]) ** 2).sum(axis=1, keepdims=True))


def ndvi_drop(x):
    """Traditional vegetation method: how much greenness was lost"""
    before, after = U_NET_BANDS.index('NDVI_before'), U_NET_BANDS.index('NDVI_after')
    return x[:, before:before+1] - x[:, after:after+1]


def load_split(split):
    return normalize(np.load(f"data/X_{split}.npy")), np.load(f"data/y_{split}.npy")


if __name__ == "__main__":
    results = {}

    X_val, y_val = load_split('val')
    X_test, y_test = load_split('test')
    for name, method in {'RGB change': rgb_change, 'NDVI drop': ndvi_drop}.items():
        #the baselines get their cutoff tuned on val too, so the comparison is fair
        val_score = method(X_val)
        candidates = np.quantile(val_score, np.linspace(0.5, 0.999, 60))
        cutoff = best_threshold(val_score, y_val, candidates)
        results[name] = scores(confusion(method(X_test) > cutoff, y_test))

    model, threshold = load_model("weights/unet_change.pth")
    probs, labels = predict_all(model, DataLoader(ChangeDataset('test'), batch_size=8), get_device())
    results['U-Net'] = scores(confusion(probs > threshold, labels))

    lines = ["| Method | mIoU | Deforestation IoU | Precision | Recall |", "|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['miou']:.3f} | {r['deforestation_iou']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |")
    table = "\n".join(lines)
    print(table)

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("results/metrics.md", "w") as f:
        f.write(table + "\n")
    print("\nSaved to results/metrics.json and results/metrics.md")
