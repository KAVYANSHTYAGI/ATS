"""Marked anchored score: equals the brute-force log-likelihood of (position, polarity), and prefers polarity-consistent motion."""
import math

import pytest
import torch

from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives import AnchoredExact

DEV = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
kw = dict(h=2.0, n_anchors=None, det_sources=True, smooth_anchors=False, visibility=False)


@pytest.mark.parametrize("dev", DEV)
def test_matches_brute_force(dev):
    torch.manual_seed(0); n, H, W = 1500, 40, 60
    b = torch.sort(torch.randint(0, 2, (n,))).values; xy = torch.rand(n, 2) * torch.tensor([W - 1., H - 1.])
    ev = EventPacket(xy, torch.rand(n), torch.where(torch.rand(n) < .5, 1., -1.), b, 2, H, W).to(dev)
    c = (5 * torch.randn(2, 2, 1, 1)).expand(2, 2, H, W).contiguous().to(dev); m = PixelTrajectories(c, K=1)
    ls, _ = AnchoredExact(marked=True, **kw).log_scores(ev, m)
    v = m.velocity(ev.xy, ev.t, ev.b); hk2 = 4 + 1 / 12
    d2 = ((ev.xy[:, None] - ev.xy[None] - v[None] * (ev.t[:, None] - ev.t[None])[..., None]) ** 2).sum(-1)
    same = (ev.b[:, None] == ev.b[None]) & ~torch.eye(n, dtype=torch.bool, device=ev.t.device)
    k = torch.exp(-d2 / (2 * hk2)) * (d2 <= 9 * hk2) * same
    ref = lambda z: torch.log(1e-2 / (H * W) + (k * z).sum(1) / (same.sum(1) * 2 * math.pi * hk2))
    pol = (ev.p[:, None] == ev.p[None]).float()
    assert torch.allclose(ls, ref(pol), atol=2e-3)
    ls0, _ = AnchoredExact(marked=False, **kw).log_scores(ev, m)
    assert torch.allclose(ls0, ref(1.0), atol=2e-3)
    assert bool((ls <= ls0 + 1e-3).all())                      # log P(p | x) <= 0


def test_polarity_breaks_a_tie_between_stripes():
    # ON and OFF edges 8 px apart moving at 4 px/window: a flow of -4 maps ON edges onto OFF edges of the previous stripe
    torch.manual_seed(1); H, W, n = 40, 120, 6000
    k = torch.randint(0, 12, (n,)); t = torch.sort(torch.rand(n)).values
    xy = torch.stack([8. * k + 10 + 4 * t, torch.rand(n) * (H - 1)], 1)
    ev = EventPacket(xy, t, torch.where(k % 2 == 0, 1., -1.), torch.zeros(n, dtype=torch.long), 1, H, W)
    def s(u, marked):
        c = torch.zeros(1, 2, H, W); c[:, 1] = u
        return float(AnchoredExact(marked=marked, **{**kw, "h": 1.0})(ev, PixelTrajectories(c, K=1))["score"])
    assert s(4., True) > max(s(u, True) for u in (-4., 0., 12.))
    assert s(4., True) - s(12., True) > s(4., False) - s(12., False)
