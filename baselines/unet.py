"""Small transparent U-Net control baseline."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.BatchNorm2d(b),
            nn.ReLU(True),
            nn.Conv2d(b, b, 3, padding=1),
            nn.BatchNorm2d(b),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e1 = Block(3, base)
        self.e2 = Block(base, base * 2)
        self.e3 = Block(base * 2, base * 4)
        self.e4 = Block(base * 4, base * 8)
        self.b = Block(base * 8, base * 16)
        self.d4 = Block(base * 16 + base * 8, base * 8)
        self.d3 = Block(base * 8 + base * 4, base * 4)
        self.d2 = Block(base * 4 + base * 2, base * 2)
        self.d1 = Block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        b = self.b(F.max_pool2d(e4, 2))
        u = lambda z, r: F.interpolate(z, size=r.shape[-2:], mode="bilinear", align_corners=False)
        z = self.d4(torch.cat([u(b, e4), e4], 1))
        z = self.d3(torch.cat([u(z, e3), e3], 1))
        z = self.d2(torch.cat([u(z, e2), e2], 1))
        z = self.d1(torch.cat([u(z, e1), e1], 1))
        return self.out(z)


def build(weights, device):
    m = UNet()
    if weights:
        q = torch.load(weights, map_location="cpu", weights_only=True)
        m.load_state_dict(q.get("model", q), strict=True)
    return m.to(device).eval()
