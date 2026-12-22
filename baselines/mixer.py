"""MixerCSeg for RGB tensors in [0, 1]. Returns raw logits in input coordinates."""

from argparse import Namespace
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..vendor.MixerCSeg.models import build_MixerCSeg
else:
    from vendor.MixerCSeg.models import build_MixerCSeg


INPUT_SIZE = 512


class Mixer(nn.Module):
    def __init__(self, nbins):
        super().__init__()
        args = Namespace(device="cpu", load_height=INPUT_SIZE, load_width=INPUT_SIZE, nbins=nbins)
        model, _ = build_MixerCSeg(args)
        # Keep the same state_dict names as both official checkpoints.
        self.backbone = model.backbone
        self.decoder = model.decoder

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("MixerCSeg expects a floating-point B×3×H×W RGB tensor in [0, 1]")
        size = rgb.shape[-2:]
        if size != (INPUT_SIZE, INPUT_SIZE):
            rgb = F.interpolate(rgb, size=INPUT_SIZE, mode="bicubic", align_corners=False).clamp(
                0, 1
            )
        logits = self.decoder(self.backbone(rgb * 2 - 1))
        if logits.shape[-2:] != size:
            logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return logits


def build(weights, device):
    """Load an official checkpoint or state_dict, or pass None to train from scratch."""
    state = None
    nbins = 36
    if weights is not None:
        # Official .pth files also store training args as argparse.Namespace.
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        with safe_globals([Namespace]) if safe_globals is not None else nullcontext():
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        nbins = state["backbone.vss_layers.0.blocks.0.1.hog_feat.0.weight"].shape[1]
    model = Mixer(nbins)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()
