"""Trains the near-real-time model on single satellite photos.  python -m src.nrt_dataset must run first"""
import argparse

import numpy as np
import torch
import torch.optim as optim

from src.data_pipeline import normalize
from src.metrics import IGNORE, confusion, scores
from src.models.unet import UNet
from src.nrt_dataset import FOLDER, SIZE, TRAIN, VAL
from src.predict import get_device
from train import loss_fn

PATCH = 256


class Site:
    def __init__(self, name):
        saved = np.load(f"{FOLDER}/{name}.npz")
        self.before = saved['before']
        self.images = np.load(f"{FOLDER}/{name}_images.npy", mmap_mode='r')
        self.clear = np.load(f"{FOLDER}/{name}_clear.npy", mmap_mode='r')
        #same labels as before: 2024 loss is a yes, and 2023 and 2025 are too close to call
        self.labels = (saved['loss_year'] == 24).astype(np.uint8)
        self.labels[np.isin(saved['loss_year'], (23, 25)) | ~saved['valid']] = IGNORE

    def patch(self, photo, row, col):
        rows, cols = slice(row, row + PATCH), slice(col, col + PATCH)
        image = np.concatenate([self.before[:, rows, cols], self.images[photo][:, rows, cols]])
        labels = self.labels[rows, cols].copy()
        labels[~self.clear[photo][rows, cols]] = IGNORE #can't grade what's under a cloud
        return normalize(image), labels


def random_batch(sites, size, rng):
    images, labels = [], []
    while len(images) < size:
        site = sites[rng.integers(len(sites))]
        x, y = site.patch(rng.integers(len(site.images)), *rng.integers(0, SIZE - PATCH + 1, 2))
        #skip mostly cloudy patches, and half of the ones where nothing happened
        if (y == IGNORE).mean() > .6 or ((y == 1).mean() < .01 and rng.random() < .5):
            continue
        turns = rng.integers(4)
        x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns)
        if rng.random() < .5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        x = x.copy()
        x[6:11] *= rng.uniform(.9, 1.1) #every photo has slightly different light and haze
        images.append(x)
        labels.append(y.copy())
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(labels))[:, None]


def validate(model, sites, device):
    model.eval()
    counts = np.zeros(4, dtype=np.int64)
    with torch.no_grad():
        for site in sites:
            for photo in range(0, len(site.images), 3):
                for row in range(0, SIZE - PATCH + 1, PATCH * 2):
                    for col in range(0, SIZE - PATCH + 1, PATCH * 2):
                        x, y = site.patch(photo, row, col)
                        probability = torch.sigmoid(model(torch.from_numpy(x)[None].to(device)))[0, 0].float().cpu().numpy()
                        counts += confusion(probability > .5, y)
    model.train()
    return scores(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1100)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--width', type=int, default=24)
    #saved under a new name, so a worse run can't replace the model that was tested
    parser.add_argument('--out', default="weights/unet_nrt_new.pth")
    args = parser.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = get_device()
    print(f"Training on device: {device}")
    train_sites, val_sites = [Site(n) for n in TRAIN], [Site(n) for n in VAL]

    model = UNet(width=args.width).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=args.steps, pct_start=.15)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best, losses = -1.0, []
    for step in range(1, args.steps + 1):
        x, y = random_batch(train_sites, args.batch_size, rng)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(x.to(device))
        loss = loss_fn(logits.float(), y.to(device))
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.item())

        if step % 100 == 0 or step == args.steps:
            val = validate(model, val_sites, device)
            print(f"Step {step}/{args.steps} | Loss: {np.mean(losses[-100:]):.4f} | Val forest loss IoU: {val['deforestation_iou']:.4f}")
            if val['deforestation_iou'] > best:
                best = val['deforestation_iou']
                weights = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
                torch.save({'model': weights, 'width': args.width, 'threshold': .3}, args.out)
    print(f"Best val IoU: {best:.4f}. Saved to {args.out}")


if __name__ == "__main__":
    main()
