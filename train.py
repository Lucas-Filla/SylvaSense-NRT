import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.data_pipeline import normalize
from src.metrics import IGNORE, best_threshold, confusion, scores
from src.models.unet import UNet
from src.predict import get_device

#The dashboard uses a different model, trained on single photos, so this one gets its own file
WEIGHTS = "weights/unet_change.pth"

class ChangeDataset(Dataset):
    def __init__(self, split, augment=False):
        #mmap reads patches from disk as needed instead of loading everything into memory
        self.X = np.load(f"data/X_{split}.npy", mmap_mode='r')
        self.y = np.load(f"data/y_{split}.npy", mmap_mode='r')
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = normalize(self.X[i]), np.array(self.y[i])
        if self.augment:
            #satellite images have no "right way up", so random turns and flips are free extra data
            turns = np.random.randint(4)
            x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns, (1, 2))
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def loss_fn(logits, target):
    """BCE + Dice. Clearings are a small part of each image, and Dice stops the model from winning by predicting nothing"""
    keep = (target != IGNORE).float()
    truth = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
    bce = (bce * keep).sum() / keep.sum().clamp(min=1)

    probs = torch.sigmoid(logits) * keep
    dice = 1 - (2 * (probs * truth).sum() + 1) / (probs.sum() + truth.sum() + 1)
    return bce + dice


def predict_all(model, loader, device):
    """Returns predicted probabilities and labels for a whole split"""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for X, y in loader:
            probs.append(torch.sigmoid(model(X.to(device))).float().cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=8, help="lower this if you run out of GPU memory")
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--patience', type=int, default=12, help="stop after this many epochs without improvement")
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = get_device()
    print(f"Training on device: {device}")

    train_set, val_set = ChangeDataset('train', augment=True), ChangeDataset('val')
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=len(train_set) > args.batch_size)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    print(f"Patches: {len(train_set)} train, {len(val_set)} val")

    model = UNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    #Lowers lr when validation IoU stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=4, factor=0.5)
    #Mixed precision: faster and uses about half the memory on a GPU
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)

    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    best_iou, stale = -1.0, 0
    print("\nTraining loop go!")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(X)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()

        probs, labels = predict_all(model, val_loader, device)
        val = scores(confusion(probs > 0.5, labels))
        scheduler.step(val['deforestation_iou'])
        print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {epoch_loss / len(train_loader):.4f} | "
              f"Val mIoU: {val['miou']:.4f} | Val deforestation IoU: {val['deforestation_iou']:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        #Only keep the weights from the best epoch
        if val['deforestation_iou'] > best_iou:
            best_iou, stale = val['deforestation_iou'], 0
            threshold = best_threshold(probs, labels, np.arange(0.1, 0.95, 0.05))
            #half precision keeps the file at ~62MB, under GitHub's 100MB limit
            weights = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            torch.save({'model': weights, 'threshold': threshold}, WEIGHTS)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"No improvement in {args.patience} epochs, stopping early")
                break

    print(f"\nTraining complete! Best val deforestation IoU: {best_iou:.4f}")
    print(f"Model saved to {WEIGHTS}")


if __name__ == "__main__":
    main()
