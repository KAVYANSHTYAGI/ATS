"""Splitting the backward pass at the network output, and the extra terms, must not change gradients."""
import pytest
import torch

from atl.train import TrainConfig, Trainer
from atl.train.trainer import PixelTrajectories, voxel_grid


@pytest.mark.parametrize("name", ["mpcm", "ats_exact"])
def test_split_backward_and_flow_tv(tmp_path, name):
    loss = {"name": "mpcm", "t_ref": 0.4} if name == "mpcm" else {"name": name, "n_anchors": None, "smooth_anchors": False, "det_sources": True, "marked": True}
    tr = Trainer(TrainConfig(dataset="synthetic", base_channels=8, batch_size=2, num_workers=0, detach_origin=True, flow_tv=10.0,
                             phe_weight=30.0, epochs=1, max_steps=1, grad_clip=0, lr=0.0, out_dir=str(tmp_path), loss=loss))
    ev = next(iter(tr.train_dl))["events"].to(tr.dev)
    def grads(split):
        tr.opt.zero_grad(set_to_none=True); tr.model.train()
        c = tr.model(voxel_grid(ev.xy, ev.t, ev.p, ev.b, 2, tr.cfg.num_bins, tr.H, tr.W)); leaf = c.detach().requires_grad_(True) if split else c
        tr.loss_fn(ev, PixelTrajectories(leaf[:, :2], K=1, detach_origin=True))["loss"].backward(retain_graph=not split)
        if split:
            v, x = tr._extra_losses(ev, leaf, 1); c.backward(leaf.grad); assert v > 0 and "phe" in x
        else:
            from atl.objectives.photometric import photometric_error
            g = lambda a: (a[..., 1:, :] - a[..., :-1, :]).abs().mean() + (a[..., :, 1:] - a[..., :, :-1]).abs().mean()
            s, _ = photometric_error(ev, PixelTrajectories(c[:, :2], K=1, detach_origin=True), c[:, 2], 0.2)
            (10 * g(c[:, :2]) + 30 * s / ev.n + 0.001 * g(c[:, 2])).backward()
        return torch.cat([p.grad.flatten() for p in tr.model.parameters()])
    a, b = grads(True), grads(False)
    assert (a - b).norm() < 1e-3 * b.norm()
    tr.train()
