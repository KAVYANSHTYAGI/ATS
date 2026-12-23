"""G0: does the published network of Guo et al. hold up on flickering night sequences?"""
import json, sys, numpy as np, torch
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.models.e2fai import load_e2fai
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
data, guo, out, *ck = sys.argv[1:]
N = {"guo": load_e2fai(guo).eval()}
for c in ck:
    n, p = c.split("="); m = UNet(15, 2, 64); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); N[n] = m.eval()
T, W, H = 16, 640, 480; R = []; pool = lambda a: torch.nn.functional.avg_pool2d(a[None, None], T)[0, 0].flatten()
def go(seqs, k, tag):
    ds = DSECFlowDataset(data, seqs, windows="gt")
    for it in torch.utils.data.DataLoader(torch.utils.data.Subset(ds, [int((j + .5) * len(ds) / k) for j in range(k)]), batch_size=1, num_workers=1, collate_fn=collate):
        ev, gt, v = it["events"], it["flow"][0], it["valid"][0]; vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, H, W); raw = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, H, W, normalize=None); r = {"set": tag, "seq": it["seqs"][0]}
        B = int(round(float(ev.duration[0]) * 1000)); tl = (ev.xy[:, 1] / T).long().clamp(0, 29) * 40 + (ev.xy[:, 0] / T).long().clamp(0, 39)
        h = torch.zeros(1200 * B).index_add_(0, tl * B + (ev.t * B).long().clamp(0, B - 1), ev.p).view(1200, B)
        P = torch.fft.rfft(h - h.mean(1, keepdim=True), dim=1).abs() ** 2; f = torch.arange(P.shape[1]) * 1000. / B; fl = P[:, (f > 89) & (f < 111)].sum(1) / P[:, 1:].sum(1).clamp(min=1e-9) > .5
        fr = pool(v.float()); ok = (fr > .2) & (torch.bincount(tl, minlength=1200) > .2 * T * T)
        for n, m in N.items():
            c = m(raw if n == "guo" else vox)[:, :2]
            for name, cc in ((n, c),) + (((n + "_swapped", c.flip(1)),) if n == "guo" and tag == "val" else ()):
                e = (PixelTrajectories(cc, K=1).flow_field(1, H, W)[0] - gt).norm(dim=0); t = pool(torch.where(v, e, 0 * e)) / fr.clamp(min=.01)
                r[name] = [float(e[v].mean()), float((e[v] > 3).float().mean() * 100), float(t[ok & fl].sum()), int((ok & fl).sum()), float(t[ok & ~fl].sum()), int((ok & ~fl).sum())]
        R.append(r)
    json.dump(R, open(out, "w"))
with torch.no_grad(): go(VAL_SEQS, 100, "val"); go(["zurich_city_01_a", "zurich_city_09_a", "zurich_city_10_a", "zurich_city_10_b"], 300, "night")
for s in ["val"] + sorted({r["seq"] for r in R if r["set"] == "night"}) + ["night"]:
    q = [r for r in R if s in (r["set"], r["seq"])]
    for n in [k for k in q[0] if k not in ("set", "seq")]:
        a = np.array([r[n] for r in q]); g = lambda i: a[:, i].sum() / a[:, i + 1].sum() if a[:, i + 1].sum() else float("nan")
        print(f"{s:17s} n={len(q):3d} {n:12s} EPE {a[:,0].mean():6.2f}  3PE {a[:,1].mean():5.1f}%  flicker tiles {g(2):6.2f}  other tiles {g(4):6.2f}")
