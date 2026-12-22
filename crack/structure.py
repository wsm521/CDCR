"""Compute directional and cross-tile evidence on stitched logits.
The residual is trained on predictions only. No connected-component truth at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F

# The farthest sample of each ray is 48 pixels from its origin.
HALO = 56
AXES = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))


def shift(t, dy, dx):
    h, w = t.shape[-2:]
    return F.pad(t, (max(0, -dx), max(0, dx), max(0, -dy), max(0, dy)))[
        ..., max(0, dy) : max(0, dy) + h, max(0, dx) : max(0, dx) + w
    ]


def features(z, mode):
    p = z.sigmoid()
    # Local contrast and support are common to all models.
    base = [z.clamp(-12, 12) / 6, p, F.avg_pool2d(p, 5, 1, 2), F.max_pool2d(p, 5, 1, 2)]
    if mode == "local":
        return torch.cat(base + [p, p, p, p], 1)
    smooth = F.max_pool2d(p, 3, 1, 1)
    pair = []
    one = []
    lateral = []
    for y, x in AXES:
        a, b = [
            sum(
                shift(
                    smooth,
                    round(y * d * sgn / max(abs(y), abs(x))),
                    round(x * d * sgn / max(abs(y), abs(x))),
                )
                for d in (4, 8, 16, 32, 48)
            )
            / 5
            for sgn in (1, -1)
        ]
        pair.append(torch.minimum(a, b))
        one.append(torch.maximum(a, b))
        lateral.append((shift(smooth, -6 * x, 6 * y) + shift(smooth, 6 * x, -6 * y)) * 0.5)
    axis = torch.cat(pair, 1)
    single = torch.cat(one, 1)
    lat = torch.cat(lateral, 1)
    best, idx = axis.max(1, keepdim=True)
    return torch.cat(
        base
        + [
            best,
            single.amax(1, keepdim=True),
            best - axis.mean(1, keepdim=True),
            best - lat.gather(1, idx),
        ],
        1,
    )


class Refiner(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("local", "direction", "full", "inside")
        self.mode = mode
        self.net = nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        # Bounded correction. Starts as the identity even on an unseen scene.
        return z + 6 * torch.tanh(self.net(features(z, self.mode)) / 6)


def segment_loss(logits, y):
    p = logits.sigmoid()
    inter = (p * y).sum((-1, -2))
    den = (p + y).sum((-1, -2))
    # Ignore Dice on truly empty patches. BCE is defined for every patch.
    has = (y.sum((-1, -2)) > 0).float()
    dice = (1 - (2 * inter + 1) / (den + 1)) * has
    return F.binary_cross_entropy_with_logits(logits, y) + dice.sum() / has.sum().clamp_min(1)


def refine_loss(logits, y, mode):
    base = segment_loss(logits, y)
    if mode not in ("full", "inside"):
        return base
    # At most one false alarm can mark a whole 128-pixel inspection tile.
    # Penalize the strongest responses per clean tile without suppressing
    # the annotated tips within positive tiles.
    def blocks(a):
        return F.pixel_unshuffle(a, 128).flatten(2).transpose(1, 2)

    empty = (blocks(y).amax(-1) == 0).float()
    bad = F.softplus(blocks(logits).topk(16, dim=-1).values).mean(-1)
    return base + 0.12 * (bad * empty).sum() / empty.sum().clamp_min(1)
