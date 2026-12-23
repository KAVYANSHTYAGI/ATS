"""INPUT IS NOT NORMALISED: use voxel_grid(..., normalize=None).  Network of Guo et al. (ICCV 2025, "Unsupervised Joint Learning of Optical Flow and Intensity"), re-implemented to load
their published checkpoint: U-Net with bilinear upsampling, 3 outputs (flow x, flow y, log intensity), and a 16 px average
pooling of the flow followed by bilinear interpolation.  Their repository states no licence: evaluate, do not redistribute."""
from __future__ import annotations

import re

import torch
import torch.nn.functional as F
from torch import nn

from .unet import DoubleConv, Down


class _Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = DoubleConv(cin, cout, cin // 2)

    def forward(self, x1, x2):
        x1 = F.interpolate(x1, scale_factor=2, mode="bilinear", align_corners=True)
        dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        return self.conv(torch.cat([x2, F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])], 1))


class E2FAINet(nn.Module):
    """voxels (B, 15, H, W) -> (B, 3, H, W): flow in OUR (y, x) coefficient order, then log intensity."""
    def __init__(self, tile: int = 16):
        super().__init__()
        self.tile = tile
        self.inc = DoubleConv(15, 64)
        self.d1, self.d2, self.d3, self.d4 = Down(64, 128), Down(128, 256), Down(256, 512), Down(512, 512)
        self.u1, self.u2, self.u3, self.u4 = _Up(1024, 256), _Up(512, 128), _Up(256, 64), _Up(128, 64)
        self.outc = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        a = self.inc(x); b = self.d1(a); c = self.d2(b); d = self.d3(c); e = self.d4(d)
        o = self.outc(self.u4(self.u3(self.u2(self.u1(e, d), c), b), a))
        f = F.interpolate(F.avg_pool2d(o[:, :2], self.tile), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f.flip(1), o[:, 2:]], 1)


def load_e2fai(path) -> E2FAINet:
    """Load the published Lightning checkpoint (weights only)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]; out = {}
    for k, v in sd.items():
        k = re.sub(r"^model\.", "", k)
        k = re.sub(r"^down(\d)\.maxpool_conv\.1\.double_conv\.", r"d\1.net.1.net.", k)
        k = re.sub(r"^up(\d)\.conv\.double_conv\.", r"u\1.conv.net.", k)
        k = re.sub(r"^inc\.double_conv\.", "inc.net.", k)
        out[re.sub(r"^outc\.conv\.", "outc.", k)] = v
    net = E2FAINet(); net.load_state_dict(out)           # strict: every tensor must match
    return net
