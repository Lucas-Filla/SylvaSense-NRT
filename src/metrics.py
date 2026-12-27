import numpy as np

IGNORE = 255


def confusion(pred, target):
    """Pixel counts (tp, fp, fn, tn), skipping ignored pixels"""
    keep = target != IGNORE
    pred, target = pred[keep].astype(bool), target[keep] == 1
    tp = np.sum(pred & target)
    fp = np.sum(pred & ~target)
    fn = np.sum(~pred & target)
    tn = np.sum(~pred & ~target)
    return np.array([tp, fp, fn, tn], dtype=np.int64)


def scores(counts):
    """IoU for each class, their mean (mIoU), precision and recall"""
    tp, fp, fn, tn = (float(c) for c in counts)
    iou = tp / max(tp + fp + fn, 1)
    background = tn / max(tn + fp + fn, 1)
    return {
        'miou': (iou + background) / 2,
        'deforestation_iou': iou,
        'precision': tp / max(tp + fp, 1),
        'recall': tp / max(tp + fn, 1),
    }


def best_threshold(score, target, candidates):
    """Cutoff with the highest deforestation IoU. Only ever call this on validation data, never test"""
    ious = [scores(confusion(score > t, target))['deforestation_iou'] for t in candidates]
    return float(candidates[int(np.argmax(ious))])
