"""Photometric error: zero at the truth of a moving ramp, positive elsewhere, and trainable end to end."""
import torch

from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.photometric import photometric_error, predecessor_times
from atl.train import TrainConfig, Trainer


def test_ramp_is_explained_only_by_the_true_speed():
    # intensity ramp g*x moving at speed v: each pixel fires a negative event every C/(g v)
    H, W, g, v, C = 40, 120, 0.1, 20.0, 0.2; dt = C / (g * v)
    xs, ys, ts = torch.meshgrid(torch.arange(30., 90.), torch.arange(5., 35.), torch.arange(0, 1, dt), indexing="ij")
    t, o = torch.sort(ts.flatten()); n = t.numel()
    ev = EventPacket(torch.stack([xs.flatten()[o], ys.flatten()[o]], 1), t, -torch.ones(n), torch.zeros(n, dtype=torch.long), 1, H, W)
    prev = predecessor_times(ev); ok = ~torch.isnan(prev)
    assert int((~ok).sum()) == 60 * 30 and torch.allclose((ev.t - prev)[ok], torch.full((int(ok.sum()),), dt), atol=1e-5)
    L = g * torch.arange(float(W)).expand(1, H, W); err = []
    for s in (0.0, 10.0, 20.0, 30.0):
        c = torch.zeros(1, 2, H, W); c[:, 1] = s
        a, k = photometric_error(ev, PixelTrajectories(c, K=1), L, C); err.append(float(a / k))
    # x_k' - x_{k-1}' = -v dt, so L changes by -g v dt = -C = p C at the true speed
    assert err[2] < 1e-4 and min(err[0], err[1], err[3]) > 0.05


def test_joint_training_step(tmp_path):
    cfg = TrainConfig(dataset="synthetic", base_channels=8, batch_size=2, num_workers=0, loss_chunk=1, detach_origin=True,
                      phe_weight=1.0, out_dir=str(tmp_path), loss={"name": "ats_exact", "n_anchors": 500, "det_sources": True, "tv_weight": 0.003})
    tr = Trainer(cfg); out = tr._chunked_step(next(iter(tr.train_dl)), 1)
    g = tr.model.outc.weight.grad
    assert g.shape[0] == 3 and float(g[2].abs().sum()) > 0 and float(g[:2].abs().sum()) > 0 and torch.isfinite(out["phe"])
    tr.validate()
