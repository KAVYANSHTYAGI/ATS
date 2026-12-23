"""Old vs new pair kernel on real windows with a trained checkpoint: loss and weight-space gradient."""
import argparse, json, os, torch
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True)
a = ap.parse_args()
from atl.train import trainer as T
d = json.load(open(a.config)); d.update(out_dir=__import__("tempfile").mkdtemp(), resume=False, anneal=None,
                                       batch_size=2, loss_chunk=1)
tr = T.Trainer(T.TrainConfig(**d))
tr.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"])
tr.model.train()
for m in tr.model.modules():                       # keep BN statistics fixed across repeated passes
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.momentum = 0.0
it = iter(tr.train_dl)
for h in (2.86, 1.0):
    batch = next(it); tr.loss_fn.set_bandwidth(h)
    res = {}
    for name, k in (("old", "1"), ("old_again", "1"), ("new", "2")):
        os.environ["ATL_PAIR_KERNEL"] = k
        torch.manual_seed(0); torch.cuda.manual_seed_all(0); tr.opt.zero_grad(set_to_none=True)
        out = tr._chunked_step(batch, 1)
        res[name] = (float(out["loss"]), torch.cat([p.grad.flatten() for p in tr.model.parameters()]).double())
    l0, g0 = res["old"]
    for name in ("old_again", "new"):
        l, g = res[name]
        print(f"h={h} {name:9s} loss {l:.6f} (old {l0:.6f})  grad cosine {float(g @ g0 / (g.norm() * g0.norm())):.6f}"
              f"  norm ratio {float(g.norm() / g0.norm()):.5f}")
