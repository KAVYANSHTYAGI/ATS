"""The chunked loss must give the whole-batch loss and gradient, with the smoothness term and anchor margin on."""
import pytest
import torch

from atl.train import TrainConfig, Trainer


@pytest.mark.parametrize("chunk", [1, 2])
def test_chunked_equals_whole(tmp_path, chunk):
    cfg = TrainConfig(dataset="synthetic", base_channels=8, batch_size=3, num_workers=0, loss_chunk=chunk,
                      detach_origin=True, out_dir=str(tmp_path),
                      loss={"name": "ats_exact", "n_anchors": None, "h": 2.0, "det_sources": True,
                            "smooth_anchors": False, "anchor_margin": 6, "tv_weight": 0.3})
    tr = Trainer(cfg)
    tr.model.train()
    full = next(iter(tr.train_dl))
    ev = full["events"]
    keep = torch.rand(ev.n) < torch.tensor([1.0, 0.1, 0.4])[ev.b] * 0.3     # very unequal samples
    keep &= (ev.b != 1) | (ev.xy[:, 0] < 40)                                 # and unequal border fractions
    full["events"] = type(ev)(ev.xy[keep], ev.t[keep], ev.p[keep], ev.b[keep], 3, ev.height, ev.width,
                              ev.duration, dict(ev.meta))

    def grads(fn):
        tr.opt.zero_grad(set_to_none=True)
        loss = fn()
        return loss, torch.cat([p.grad.flatten() for p in tr.model.parameters()]).double()

    def whole():
        e, motion = tr.motion_from_batch(full)
        out = tr.loss_fn(e, motion)
        out["loss"].backward()
        return float(out["loss"])

    l0, g0 = grads(whole)
    l1, g1 = grads(lambda: float(tr._chunked_step(full, 1)["loss"]))
    assert abs(l1 - l0) < 1e-5 * abs(l0)
    assert (g1 - g0).norm() < 1e-3 * g0.norm()
