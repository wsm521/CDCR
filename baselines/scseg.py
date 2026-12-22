"""SCSegamba CVPR 2025. Takes RGB floats in [0,1], returns single-channel logits."""

from argparse import Namespace
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..vendor.SCSegamba.models import build_model
else:
    from vendor.SCSegamba.models import build_model


INPUT_SIZE = 512


class SCSegamba(nn.Module):
    def __init__(self):
        super().__init__()
        model, _ = build_model(Namespace(device="cpu"))
        # Preserve all state keys, including the two unused decoder modules.
        self.backbone = model.backbone
        self.MFS = model.MFS
        # These two modules have weights but are never called by upstream MFS.forward.
        self.MFS.GBC_8.requires_grad_(False)
        self.MFS.GN_C.requires_grad_(False)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("SCSegamba expects a floating-point B×3×H×W RGB tensor in [0, 1]")
        size = rgb.shape[-2:]
        if size != (INPUT_SIZE, INPUT_SIZE):
            rgb = F.interpolate(rgb, size=INPUT_SIZE, mode="bicubic", align_corners=False).clamp(
                0, 1
            )
        logits = self.MFS(self.backbone(rgb * 2 - 1))
        if logits.shape[-2:] != size:
            logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return logits


def build(weights, device):
    """Strictly load a published checkpoint or state dict. None initializes a fresh model."""
    model = SCSegamba()
    if weights is not None:
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        with safe_globals([Namespace]) if safe_globals is not None else nullcontext():
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()
