"""Does our Guo-style loss prefer Guo's own trained flow to zero flow?  If not, the loss is mis-scaled (CPU is enough)."""
import sys, numpy as np, torch
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models.e2fai import load_e2fai
from atl.motion import PixelTrajectories
from atl.objectives.mpcm import MotionPriorCMaxLoss
from atl.objectives.photometric import photometric_error
from atl.ops import voxel_grid
data, guo, n = sys.argv[1], load_e2fai(sys.argv[2]).eval(), int(sys.argv[3])
ds = DSECFlowDataset(data, VAL_SEQS, windows="gt"); R = {}
grad = lambda a: (a[..., 1:, :] - a[..., :-1, :]).abs().mean() + (a[..., :, 1:] - a[..., :, :-1]).abs().mean()
with torch.no_grad():
    for q in range(n):
        it = collate([ds[int((q + .5) * len(ds) / n)]]); ev = it["events"]
        o = guo(voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, 480, 640, normalize=None)); flow, L = o[:, :2], o[:, 2]
        for name, c in (("guo", flow), ("zero", 0 * flow)):
            m = PixelTrajectories(c, K=1); torch.manual_seed(q)
            sub = ev.subsample(200_000, generator=torch.Generator().manual_seed(q)); focus = float(np.mean([float(MotionPriorCMaxLoss(t_ref=t, smooth_weight=0)(sub, m)["loss"]) for t in (.1, .5, .9)]))
            s, k = photometric_error(ev, m, L, 0.2)
            R.setdefault(name, []).append([focus, 10 * float(grad(c)), 30 * float(s) / ev.n, 30 * float(s / k.clamp(min=1))])
print("             focus   10*TV   30*PhE(/all events)  30*PhE(/usable)   focus+TV   focus+TV+PhE")
for k, v in R.items():
    a = np.mean(v, 0); print(f"{k:6s}     {a[0]:6.3f}  {a[1]:6.3f}  {a[2]:10.3f}  {a[3]:18.3f}  {a[0]+a[1]:12.3f}  {a[0]+a[1]+a[2]:10.3f}")
