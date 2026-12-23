"""Whole-batch vs chunked loss and weight gradient on real windows (anchor smoothing noise off, so both are exact)."""
import argparse, torch, yaml
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--ckpt", required=True); ap.add_argument("--h", type=float, default=2.86)
a = ap.parse_args()
from atl.train import TrainConfig, Trainer
d = yaml.safe_load(open(a.config))
d.update(data_root=a.data, out_dir=__import__("tempfile").mkdtemp(), resume=False, anneal=None,
         batch_size=2, num_workers=2)
d["loss"].update(smooth_anchors=False, h=a.h)
tr = Trainer(TrainConfig(**d))
tr.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"]); tr.model.train()
for m in tr.model.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.momentum = 0.0
batch = next(iter(tr.train_dl))


def whole():
    ev, motion = tr.motion_from_batch(batch)
    out = tr.loss_fn(ev, motion); out["loss"].backward(); return float(out["loss"])


res = {}
for name, fn in (("whole", whole), ("whole_again", whole), ("chunked", lambda: float(tr._chunked_step(batch, 1)["loss"]))):
    tr.opt.zero_grad(set_to_none=True)
    res[name] = (fn(), torch.cat([p.grad.flatten() for p in tr.model.parameters()]).double())
l0, g0 = res["whole"]
for name, (l, g) in res.items():
    print(f"{name:12s} loss {l:.6f}  grad cosine {float(g @ g0 / (g.norm() * g0.norm())):.6f}  "
          f"rel error {float((g - g0).norm() / g0.norm()):.5f}")
