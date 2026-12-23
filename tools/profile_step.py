"""Stage-by-stage GPU timing of real optimizer steps (same code path as training: Trainer._chunked_step).

    python tools/profile_step.py --config <run>/config.json --ckpt <run>/last.pt --h 2.86 [--set k=v ...]

Every timed region is bracketed by torch.cuda.synchronize(), so the numbers are wall time including the GPU work.
Nested regions are reported separately; "loss other" is the remainder of the loss call.
"""
import argparse, collections, json, time
import torch
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--h", type=float, default=2.86)
ap.add_argument("--updates", type=int, default=1, help="optimizer steps to time (after one warm-up micro-batch)")
ap.add_argument("--set", action="append", default=[])
a = ap.parse_args()

from atl.train import trainer as T
from atl.objectives import ats
from atl.ops import functional as F
from atl.ops._ext import get_ext
from atl.motion import PixelTrajectories

TIMES, CALLS = collections.defaultdict(float), collections.defaultdict(int)
ON = [False]


def timed(name, fn):
    def w(*args, **kw):
        if not ON[0]:
            return fn(*args, **kw)
        torch.cuda.synchronize(); t = time.perf_counter()
        out = fn(*args, **kw)
        torch.cuda.synchronize(); TIMES[name] += time.perf_counter() - t; CALLS[name] += 1
        return out
    return w


ext = get_ext()
ext.ats_pair_fwd = timed("pair kernel forward", ext.ats_pair_fwd)
ext.ats_pair_bwd = timed("pair kernel backward", ext.ats_pair_bwd)
F.build_pair_plan = timed("neighbour plan (expand + sort)", F.build_pair_plan)
if hasattr(ext, "ats2_pair_fwd"):
    ext.ats2_pair_fwd = timed("pair kernel v2 forward", ext.ats2_pair_fwd)
    ext.ats2_pair_bwd = timed("pair kernel v2 backward", ext.ats2_pair_bwd)
    F.build_pair_plan2 = timed("neighbour plan v2", F.build_pair_plan2)
ats.visible_fraction = timed("visibility correction", ats.visible_fraction)
ats.window_counts = timed("window counts", ats.window_counts)
T.voxel_grid = timed("voxel grid", T.voxel_grid)
PixelTrajectories.velocity = timed("velocity (origin solve)", PixelTrajectories.velocity)

# backward passes and host-to-device copy (the remainder of the update after these is CPU-side work and indexing)
_bw = torch.Tensor.backward
_unet = timed("UNet backward", _bw)
_loss = timed("loss backward (incl. pair kernel)", _bw)
torch.Tensor.backward = lambda self, *x, **k: (_unet if self.ndim == 4 else _loss)(self, *x, **k)
from atl.core.events import EventPacket
EventPacket.to = timed("events to GPU", EventPacket.to)
EventPacket.subsample = timed("event subsample", EventPacket.subsample)

d = json.load(open(a.config))
d.update(out_dir=__import__("tempfile").mkdtemp(), resume=False, anneal=None, anneal_tau=None)
for kv in a.set:
    k, v = kv.split("=", 1)
    tgt = d
    *path, last = k.split(".")
    for p in path:
        tgt = tgt[p]
    tgt[last] = yaml.safe_load(v)
cfg = T.TrainConfig(**d)
tr = T.Trainer(cfg)
tr.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"])
tr.loss_fn.set_bandwidth(a.h) if hasattr(tr.loss_fn, "set_bandwidth") else None
tr.loss_fn = type("Timed", (), {"__call__": staticmethod(timed("loss forward (total)", tr.loss_fn))})()
tr.model.forward = timed("UNet forward", tr.model.forward)
tr.model.train()
acc = max(cfg.accum_steps, 1)

it = iter(tr.train_dl)
n_batches = 1 + a.updates * acc
t = time.perf_counter(); batches = [next(it) for _ in range(n_batches)]; load = time.perf_counter() - t
tr._chunked_step(batches[0], acc); tr.opt.zero_grad(set_to_none=True)          # warm-up (allocator, cudnn)
torch.cuda.reset_peak_memory_stats(); ON[0] = True
torch.cuda.synchronize(); t0 = time.perf_counter(); n_ev = 0
for i, b in enumerate(batches[1:]):
    n_ev += b["events"].n
    tr._chunked_step(b, acc)
    if (i + 1) % acc == 0:
        torch.nn.utils.clip_grad_norm_(tr.model.parameters(), cfg.grad_clip or 1e9)
        timed("optimizer step", tr.opt.step)(); tr.opt.zero_grad(set_to_none=True)
torch.cuda.synchronize(); total = time.perf_counter() - t0
u = a.updates
rows = {k: v / u for k, v in TIMES.items()}
print(f"h={a.h}  overrides={a.set}  events/update={n_ev / u / 1e6:.1f}M  peak mem={torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
print(f"TOTAL per update: {total / u:.2f} s   (cold data fetch for {n_batches} batches: {load:.1f} s)")
for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
    print(f"  {k:34s} {v:8.3f} s  {100 * v / (total / u):5.1f}%  calls={CALLS[k] // u}")
