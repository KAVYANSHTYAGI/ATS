"""C1: where and why does the official network fail on unseen sequences?  Tile statistics and input interventions."""
import sys, numpy as np, torch
from atl.data.dsec import DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
data, off, ours = sys.argv[1:]; H, W, T = 480, 640, 16
def net(p):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return n.eval()
N = {"official": net(off), "ours": net(ours)}
ds = DSECFlowDataset(data, ["zurich_city_09_a", "zurich_city_10_a", "zurich_city_10_b"], windows="gt")
pool = lambda a: torch.nn.functional.avg_pool2d(a[None, None], T)[0, 0]
I, rows = {n: {} for n in N}, []
with torch.no_grad():
    for q in range(24):
        it = collate([ds[int((q + .5) * len(ds) / 24)]]); ev, gt, v = it["events"], it["flow"][0], it["valid"][0]
        px = ev.xy[:, 1].round().long().clamp(0, H - 1) * W + ev.xy[:, 0].round().long().clamp(0, W - 1)
        cnt = torch.bincount(px, minlength=H * W).float(); pos = torch.bincount(px, weights=(ev.p > 0).float(), minlength=H * W).float()
        def run(keep=None, clip=None):
            e = ev if keep is None else ev.select(keep); x = voxel_grid(e.xy, e.t, e.p, e.b, 1, 15, H, W); x = x if clip is None else x.clamp(-clip, clip)
            return {n: (PixelTrajectories(m(x), K=1).flow_field(1, H, W)[0] - gt).norm(dim=0) for n, m in N.items()}, x
        base, x = run(); g = torch.Generator().manual_seed(q)
        var = {"as is": base, "drop top 1% pixels": run((cnt < cnt[cnt > 0].quantile(.99))[px])[0], "drop top 5% pixels": run((cnt < cnt[cnt > 0].quantile(.95))[px])[0],
               "keep 50% events": run(torch.rand(ev.n, generator=g) < .5)[0], "keep 25% events": run(torch.rand(ev.n, generator=g) < .25)[0],
               "clip voxels at 3": run(clip=3.)[0], "clip voxels at 1.5": run(clip=1.5)[0]}
        for k, d in var.items():
            for n in N: I[n].setdefault(k, []).append(float(d[n][v].mean()))
        f = pool(v.float()); ok = f > .2; c = pool(cnt.view(H, W)); b = pool((2 * pos - cnt).abs().view(H, W)) / c.clamp(min=.01); mx = torch.nn.functional.max_pool2d(cnt.view(1, 1, H, W), T)[0, 0]
        sp = pool(torch.where(v, gt.norm(dim=0), 0 * gt[0])) / f.clamp(min=.01); yy = torch.arange(H // T)[:, None].expand(H // T, W // T) * T
        for n in ("official",):
            e = pool(torch.where(v, base[n], 0 * base[n])) / f.clamp(min=.01); eo = pool(torch.where(v, base["ours"], 0 * gt[0])) / f.clamp(min=.01)
            rows.append(torch.stack([e, eo, c, b, mx, sp, yy.float()], -1)[ok])
r = torch.cat(rows).numpy(); bad = r[:, 0] > 10; print("tiles", len(r), "official EPE>10:", round(bad.mean(), 3))
for j, k in enumerate(("official EPE", "ours EPE", "events/px", "|net polarity|/events", "max events at a pixel", "GT speed", "row")): print(f"{k:24s} bad median {np.median(r[bad, j]):8.2f}   good median {np.median(r[~bad, j]):8.2f}")
for j, k in ((2, "events/px"), (5, "GT speed"), (6, "row"), (3, "net polarity")):
    qs = np.quantile(r[:, j], [0, .2, .4, .6, .8, 1]); print(k, [f"{a:.1f}-{b:.1f}: {np.mean(bad[(r[:, j] >= a) & (r[:, j] <= b)]):.2f}" for a, b in zip(qs, qs[1:])])
for k in I["official"]: print(f"{k:22s} official {np.mean(I['official'][k]):7.2f}   ours {np.mean(I['ours'][k]):6.2f}")
