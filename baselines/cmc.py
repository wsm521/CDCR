"""CMC-Net with ImageNet RGB normalization and single-channel logit output."""

import torch
from torch.nn import functional as F

if "." in __package__:
    from ..vendor.CMCNet.src.Net import Net_final
else:
    from vendor.CMCNet.src.Net import Net_final


class CMCNet(Net_final):
    def __init__(self):
        super().__init__()
        for key, values in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
            self.register_buffer(key, torch.tensor(values).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError("CMC-Net expects a floating-point B×3×H×W RGB tensor in [0, 1]")
        height, width = rgb.shape[-2:]
        x = (rgb - self.mean) / self.std
        if height % 32 or width % 32:
            x = F.pad(x, (0, -width % 32, 0, -height % 32), mode="replicate")
        return super().forward(x)[..., :height, :width]


def build(weights, device):
    """Pass None for random initialization or the path of an adapted checkpoint."""
    model = CMCNet()
    if weights is not None:
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt.get("model", ckpt.get("state_dict", ckpt)), strict=True)
    return model.to(device).eval()
