"""N2: how do trained networks degrade when uniform noise is added to real windows?"""
import json, sys, numpy as np, torch
from atl.core.events import EventPacket
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import mpcm as M
from atl.ops import voxel_grid
data, out, *ck = sys.argv[1:]; nets = {}
for c in ck:
    n, p = c.split("="); m = UNet(15, 2, 64); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); nets[n] = m.eval()
ds = DSECFlowDataset(data, VAL_SEQS, windows="gt"); L = (0, .5, 1, 2, 4); E = {n: {l: [] for l in L} for n in nets}; pref = {l: [] for l in L[1:]}
def focus(ev, c): m = PixelTrajectories(c, K=1); return float(np.mean([float(M.MotionPriorCMaxLoss(t_ref=t, smooth_weight=0)(ev, m)["loss"]) for t in (.1, .5, .9)]))
with torch.no_grad():
    for q in range(24):
        it = collate([ds[int((q + .6) * len(ds) / 24)]]); ev, gt, v = it["events"], it["flow"][0], it["valid"][0]; clean = None
        for l in L:
            g = torch.Generator().manual_seed(q); n = int(2 * l * 307200)
            t = torch.cat([ev.t, torch.rand(n, generator=g)]); o = torch.argsort(t); x = torch.cat([ev.xy, torch.rand(n, 2, generator=g) * torch.tensor([639., 479.])])[o]
            p = torch.cat([ev.p, torch.where(torch.arange(n) % 2 == 0, 1., -1.)])[o]; z = EventPacket(x, t[o], p, torch.zeros(len(t), dtype=torch.long), 1, 480, 640)
            vox = voxel_grid(z.xy, z.t, z.p, z.b, 1, 15, 480, 640)
            for k, m in nets.items():
                c = m(vox); E[k][l].append(float((PixelTrajectories(c, K=1).flow_field(1, 480, 640)[0] - gt).norm(dim=0)[v].mean()))
                if k == "official":
                    if l == 0: clean = c
                    elif q % 4 == 0: pref[l].append((focus(z, c), focus(z, clean)))
json.dump({"E": E, "pref": pref}, open(out, "w")); print("mean EPE at noise", L)
for k in nets: a = [np.mean(E[k][l]) for l in L]; print(f"{k:10s}", *(f"{x:7.2f}" for x in a), "  factor at 2: %.2f" % (a[3] / a[0]))
for l in L[1:]: print("focus prefers noisy-input flow at", l, sum(a < b for a, b in pref[l]), "/", len(pref[l]))
