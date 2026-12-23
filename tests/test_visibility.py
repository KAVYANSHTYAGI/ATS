"""visible_fraction with a cached trajectory origin equals the naive per-slice transport."""
import torch

from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.ats import visible_fraction


class _NoCache:
    """Hides ``origin`` so visible_fraction takes the generic transport path."""
    def __init__(self, m):
        self.transport = m.transport


def test_cached_origin_is_exact():
    torch.manual_seed(0)
    n, H, W = 5000, 64, 96
    xy = torch.rand(n, 2) * torch.tensor([W - 1.0, H - 1.0])
    ev = EventPacket(xy, torch.rand(n), torch.ones(n), torch.zeros(n, dtype=torch.long), 1, H, W, None, {})
    m = PixelTrajectories(8 * torch.randn(1, 2, H, W), K=1)
    fast = visible_fraction(m, ev.xy, ev.t, ev.b, ev, 1.0)
    slow = visible_fraction(_NoCache(m), ev.xy, ev.t, ev.b, ev, 1.0)
    assert torch.equal(fast, slow)
