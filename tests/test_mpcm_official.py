"""Our MotionPriorCMax loss against values and gradients produced by the official FocusLoss (tub-rip/MotionPriorCMax)."""
from pathlib import Path

import torch

from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.mpcm import MotionPriorCMaxLoss


def test_matches_official_focus_loss():
    d = torch.load(Path(__file__).with_name("mpcm_official.pt"), weights_only=True)
    n = d["t"].numel()
    ev = EventPacket(d["xy"], d["t"], d["p"], torch.zeros(n, dtype=torch.long), 1, *d["coeff"].shape[-2:])
    c = d["coeff"].clone().requires_grad_(True)
    out = MotionPriorCMaxLoss(t_ref=d["t_ref"])(ev, PixelTrajectories(c, K=1))
    out["loss"].backward()
    assert abs(float(out["focus"]) - d["focus"]) < 1e-5 * d["focus"]
    assert abs(float(out["smooth"]) - d["smooth"]) < 1e-5 * d["smooth"]
    assert (c.grad - d["grad"]).norm() < 1e-3 * d["grad"].norm()
