"""All crops are native resolution. Training never samples a test set."""
import csv
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

INDEX = Path("data/index.csv")
TILE = 512


@lru_cache(None)
def index():
    with INDEX.open() as f:
        return list(csv.DictReader(f))


def subset(ds, split, smoke=False):
    rows = [r for r in index() if (r["ds"], r["split"]) == (ds, split)]
    if not rows:
        raise ValueError((ds, split))
    if smoke:
        assert split != "test"
        return rows[:2]
    return rows


def read(r, labels_only=False):
    p = "data/ready/" + r["key"]
    y = cv2.imread(p + ".png", cv2.IMREAD_GRAYSCALE)
    if y is None or y.shape != (int(r["h"]), int(r["w"])):
        raise OSError(p)
    y = (y > 0).astype(np.uint8)
    if labels_only:
        return y
    x = cv2.imread(p + ".jpg", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if x is None or x.shape[:2] != y.shape:
        raise OSError(p)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB), y


def grid(h, w):
    # Equal split of the unused border, not a thin final tile of padding.
    H, W = [((d + TILE - 1) // TILE) * TILE for d in (h, w)]
    return H, W, (H - h) // 2, (W - w) // 2


def crop_pair(x, y, rng, size, focus=0.55):
    h, w = y.shape
    if min(h, w) < size:
        add = (max(size - h, 0), max(size - w, 0))
        x = cv2.copyMakeBorder(x, 0, add[0], 0, add[1], cv2.BORDER_REFLECT_101)
        y = cv2.copyMakeBorder(y, 0, add[0], 0, add[1], cv2.BORDER_REFLECT_101)
        h, w = y.shape
    if rng.random() < focus and y.any():
        yy, xx = np.nonzero(y)
        j = rng.integers(len(yy))
        top = int(np.clip(yy[j] - rng.integers(size), 0, h - size))
        left = int(np.clip(xx[j] - rng.integers(size), 0, w - size))
    else:
        top, left = rng.integers(h - size + 1), rng.integers(w - size + 1)
    return x[top : top + size, left : left + size], y[top : top + size, left : left + size]


def augment(x, y, rng):
    if rng.integers(2):
        x, y = x[:, ::-1], y[:, ::-1]
    k = int(rng.integers(4))
    return np.rot90(x, k).copy(), np.rot90(y, k).copy()


class TrainImages(Dataset):
    def __init__(self, rows, seed, epoch, reps, validation=False):
        expected = "val" if validation else "train"
        assert rows and all(r["split"] == expected for r in rows)
        self.rows = rows
        self.seed = seed + epoch * 100000
        self.reps = reps

    def __len__(self):
        return len(self.rows) * self.reps

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed + i)
        x, y = read(self.rows[i % len(self.rows)])
        x, y = augment(*crop_pair(x, y, rng, TILE), rng)
        return torch.from_numpy(x).permute(2, 0, 1).float() / 255, torch.from_numpy(y).float()[None]


def materialize(r, cache):
    return cache / (r["key"] + ".npy")


@torch.inference_mode()
def predict(net, image, device, stride=TILE):
    """Tile logits once. Optional overlapped inference is a separate strong control."""
    h, w = image.shape[:2]
    H, W, y, x = grid(h, w)
    a = cv2.copyMakeBorder(image, y, H - h - y, x, W - w - x, cv2.BORDER_REFLECT_101)
    assert TILE % stride == 0
    result = np.zeros((H, W), np.float32)
    norm = np.zeros_like(result)
    weights = np.ones((TILE, TILE), np.float32)
    if stride < TILE:
        f = np.maximum(0.05, np.hanning(TILE)).astype(np.float32)
        weights = np.outer(f, f)
    for top in range(0, H - TILE + 1, stride):
        for left in range(0, W - TILE + 1, stride):
            patch = a[top : top + TILE, left : left + TILE]
            t = torch.from_numpy(patch.copy()).permute(2, 0, 1).float()[None].to(device) / 255
            val = net(t)[0, 0].float().cpu().numpy()
            result[top : top + TILE, left : left + TILE] += val * weights
            norm[top : top + TILE, left : left + TILE] += weights
    if not np.isfinite(result).all() or norm.min() <= 0:
        raise FloatingPointError("invalid segmentation logits")
    return (result / norm)[y : y + h, x : x + w].copy()
