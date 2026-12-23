"""Event-based photometric error (Guo et al., ICCV 2025, arXiv 2503.17262, eqs. 1-5), re-implemented from the paper.

Each event k and its predecessor k-1 at the same pixel differ in log intensity by p_k C.  Transported to t = 1:
    eps_k = L(x_k + (1 - t_k) v) - L(x_k + (1 - t_{k-1}) v) - p_k C,      loss = mean |eps_k|.
It couples the flow v with a predicted log-intensity image L, and is differentiable in both."""
from __future__ import annotations

import torch

from ..core.events import EventPacket
from ..ops import gather


@torch.no_grad()
def predecessor_times(ev: EventPacket) -> torch.Tensor:
    """Time of the previous event of the same sample at exactly the same (rectified) position; NaN if there is none."""
    q = (ev.xy.double() * 1024).round().long() + 4096                 # rectified pixels are distinct at this resolution
    key = (ev.b * (1 << 21) + q[:, 1]) * (1 << 21) + q[:, 0]
    o = torch.argsort(ev.t, stable=True); o = o[torch.argsort(key[o], stable=True)]
    same = key[o][1:] == key[o][:-1]
    prev = torch.full_like(ev.t, float("nan"))
    prev[o[1:][same]] = ev.t[o[:-1][same]]
    return prev


def photometric_error(ev: EventPacket, motion, log_intensity: torch.Tensor, C: float = 0.2):
    """(sum of |eps| over usable events, number of usable events); ``log_intensity`` is (B, H, W)."""
    tp = predecessor_times(ev); k = ~torch.isnan(tp)
    x, t, b, p, tp = ev.xy[k], ev.t[k], ev.b[k], ev.p[k], tp[k]
    v = motion.velocity(x, t, b)
    a, c = x + (1 - t)[:, None] * v, x + (1 - tp)[:, None] * v
    inside = lambda z: (z[:, 0] >= 0) & (z[:, 0] <= ev.width - 1) & (z[:, 1] >= 0) & (z[:, 1] <= ev.height - 1)
    ok = (inside(a) & inside(c)).float()
    eps = gather(log_intensity, a, b) - gather(log_intensity, c, b) - p * C
    return (eps.abs() * ok).sum(), ok.sum()
