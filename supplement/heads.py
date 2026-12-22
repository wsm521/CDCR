"""Factorial V1 ablation on frozen, native-resolution backbone logits."""
from pathlib import Path
import time

import numpy as np
import torch

from crack.data import TILE, augment, crop_pair, grid, read
from crack.engine import cached, save, seed_all
from crack.structure import Refiner, refine_loss


# Feature mode and loss mode are independent switches. Only 'full' invokes
# the original 0.12-weighted penalty on the 16 highest empty-cell logits.
MODES = {
    "local": ("local", "local"),
    "local_bfps": ("local", "full"),
    "direction": ("direction", "direction"),
    "full": ("full", "full"),
}


def _settings(mode):
    if mode not in MODES:
        raise ValueError(f"unknown head configuration {mode!r}")
    return MODES[mode]


def _checkpoint(path, mode, seed=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Original V1 checkpoints contain model/epoch only, with the mode in the filename.
    if "mode" not in state and mode == "local_bfps":
        raise ValueError(f"unidentified local_bfps checkpoint {path}")
    if state.get("mode", mode) != mode:
        raise ValueError(f"wrong head mode in {path}")
    if seed is not None and state.get("seed", seed) != seed:
        raise ValueError(f"wrong training seed in {path}")
    return state


def load_head(path, mode, device):
    feature_mode, _ = _settings(mode)
    model = Refiner(feature_mode).to(device)
    model.load_state_dict(_checkpoint(path, mode)["model"])
    return model.eval()


def _batch(z, y, rng, device):
    """Same draws, order and augmentations as crack.engine.fit_head."""
    h, w = z.shape
    pairs = []
    for rep in range(2):
        if not rep and min(h, w) >= 256 and max(h, w) > TILE:
            _, _, dy, dx = grid(h, w)
            ys = list(range(TILE - dy, h, TILE))
            xs = list(range(TILE - dx, w, TILE))
            yy, xx = rng.integers(h), rng.integers(w)
            if ys and (not xs or rng.random() < 0.5):
                yy = rng.choice(ys)
            else:
                xx = rng.choice(xs)
            a = int(np.clip(yy - 128, 0, h - 256))
            b = int(np.clip(xx - 128, 0, w - 256))
            p, m = z[a : a + 256, b : b + 256], y[a : a + 256, b : b + 256]
        else:
            p, m = crop_pair(z, y, rng, 256)
        pairs.append(augment(p, m, rng))
    return [torch.from_numpy(np.stack(q)).float()[:, None].to(device) for q in zip(*pairs)]


def fit_head(rows, cache, dst, device, seed, mode, epochs=15):
    feature_mode, loss_mode = _settings(mode)
    if epochs < 1 or not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("positive epoch count and training rows only")
    dst, cache = Path(dst), Path(cache)
    if dst.resolve().is_relative_to(cache.resolve()):
        raise ValueError("head checkpoints must be outside the logit cache")
    fin, last = dst / f"{mode}.pt", dst / f"{mode}_last.pt"
    seed_all(seed)
    model = Refiner(feature_mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    start = 0
    if fin.exists() or last.exists():
        current = fin if fin.exists() else last
        q = _checkpoint(current, mode, seed)
        model.load_state_dict(q["model"])
        start = q["epoch"]
        if start < 1 or start > epochs or (current == fin and start != epochs):
            raise ValueError(f"incompatible epoch in {current}")
        if current == fin:
            return model.eval()
        opt.load_state_dict(q["opt"])
    for ep in range(start, epochs):
        rng = np.random.default_rng(seed + ep)
        total = 0.0
        t = time.monotonic()
        for j in rng.permutation(len(rows)):
            row = rows[j]
            x, y = _batch(cached(row, cache), read(row, True), rng, device)
            loss = refine_loss(model(x), y, loss_mode)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite head loss in {mode}, epoch {ep+1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        save(
            dict(
                epoch=ep + 1, model=model.state_dict(), opt=opt.state_dict(), seed=seed, mode=mode
            ),
            last,
        )
        print(
            f"{mode} epoch {ep+1}/{epochs}  train {total/len(rows):.5f}  "
            f"{time.monotonic()-t:.1f}s",
            flush=True,
        )
    save(dict(model=model.state_dict(), epoch=epochs, seed=seed, mode=mode), fin)
    return model.eval()
