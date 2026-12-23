"""Score many checkpoints on fixed unseen windows; split errors by distance to events and by image third."""
import json, sys, numpy as np, torch
from atl.data.dsec import DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
data, out, *ck = sys.argv[1:]
nets = {}
for c in ck:
    n, p = c.split("="); m = UNet(15, 2, 64); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); nets[n] = m.eval()
ds = DSECFlowDataset(data, ["zurich_city_09_a", "zurich_city_10_b"], windows="gt"); N = 60; R = {n: [] for n in nets}
with torch.no_grad():
    for it in torch.utils.data.DataLoader(torch.utils.data.Subset(ds, [int((j + .5) * len(ds) / N) for j in range(N)]), batch_size=1, num_workers=2, collate_fn=collate):
        ev, gt, v = it["events"], it["flow"][0], it["valid"][0]; vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, 480, 640)
        o = torch.zeros(480, 640); o[ev.xy[:, 1].round().long().clamp(0, 479), ev.xy[:, 0].round().long().clamp(0, 639)] = 1
        near = torch.nn.functional.max_pool2d(o[None, None], 3, 1, 1)[0, 0] > 0
        row = torch.arange(480)[:, None].expand(480, 640)
        for n, m in nets.items():
            e = (PixelTrajectories(m(vox), K=1).flow_field(1, 480, 640)[0] - gt).norm(dim=0); f = lambda k: float(e[v & k].mean()) if (v & k).any() else float("nan")
            R[n].append([f(near | ~near), f(near), f(~near), f(row < 160), f((row >= 160) & (row < 320)), f(row >= 320), float((e[v] > 3).float().mean() * 100), float((v & near).sum() / v.sum())])
json.dump(R, open(out, "w"))
print("net                  EPE   near-ev  far-ev   top    mid   bottom  3PE%  frac-near")
for n, r in R.items(): print(f"{n:18s}", *(f"{x:7.2f}" for x in np.nanmean(np.array(r), 0)))
