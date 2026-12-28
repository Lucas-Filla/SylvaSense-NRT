"""Saves a side-by-side picture of the model's prediction on a held-out test patch"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_pipeline import U_NET_BANDS
from src.predict import load_model, predict


def to_rgb(raw, when):
    """True color picture from a raw (12, H, W) image. when = 'before' or 'after'"""
    rgb = np.stack([raw[U_NET_BANDS.index(f"{b}_{when}")] for b in ('B4', 'B3', 'B2')], axis=-1)
    return np.clip(rgb / 2500.0, 0, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch', type=int, help="test patch number (default: the one with the most deforestation)")
    args = parser.parse_args()

    X, y = np.load('data/X_test.npy', mmap_mode='r'), np.load('data/y_test.npy', mmap_mode='r')
    patch = args.patch if args.patch is not None else int((y == 1).sum(axis=(1, 2, 3)).argmax())

    model, threshold = load_model("weights/unet_change.pth")
    prediction = predict(model, X[patch]) > threshold

    panels = [
        ("Before (2023)", to_rgb(X[patch], 'before')),
        ("After (2025)", to_rgb(X[patch], 'after')),
        ("Hansen 2024 loss", y[patch, 0] == 1),
        ("U-Net prediction", prediction),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig("results/example.png", dpi=120)
    print(f"Test patch {patch} saved to results/example.png")
