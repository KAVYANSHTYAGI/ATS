"""J1: does the 100 Hz rhythm itself break the networks or the focus loss?"""
import sys, json, numpy as np, torch
from atl.core.events import EventPacket
from atl.data.dsec import DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import mpcm as M
from atl.ops import voxel_grid
data, out, *ck = sys.argv[1:]; N = {}
for c in ck:
    n, p = c.split("="); m = UNet(15, 2, 64); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); N[n] = m.eval()
ds = DSECFlowDataset(data, ["zurich_city_09_a", "zurich_city_10_a", "zurich_city_10_b"], windows="gt"); R = []
def focus(ev, c): return float(np.mean([float(M.MotionPriorCMaxLoss(t_ref=t, smooth_weight=0)(ev, PixelTrajectories(c, K=1))["loss"]) for t in (.1, .5, .9)]))
def hz(ev, ms): B = int(round(ms)); h = torch.zeros(B).index_add_(0, (ev.t * B).long().clamp(0, B - 1), ev.p); P = torch.fft.rfft(h - h.mean()).abs() ** 2; f = torch.arange(len(P)) * 1000. / B; return float(P[(f > 89) & (f < 111)].sum() / P[1:].sum())
with torch.no_grad():
    for q in range(30):
        it = collate([ds[int((q + .75) * len(ds) / 30)]]); ev, gt, v = it["events"], it["flow"][0], it["valid"][0]; ms = float(ev.duration[0]) * 1000; g = torch.Generator().manual_seed(q)
        def jit(d):
            t = ev.t + d / ms; t = torch.where((t < 0) | (t > 1), ev.t - d / ms, t).clamp(0, 1); t, o = torch.sort(t); return EventPacket(ev.xy[o], t, ev.p[o], ev.b, 1, 480, 640)
        u = torch.rand(ev.n, generator=g); V = {"as is": ev, "ERASE": jit(10 * u - 5), "KEEP": jit(torch.where(u < 1 / 24, 10., torch.where(u < 1 / 12, -10., 0.)))}
        r = {}
        for k, e in V.items():
            x = voxel_grid(e.xy, e.t, e.p, e.b, 1, 15, 480, 640); r[k] = {"hz": hz(e, ms)}
            for n, m in N.items():
                c = m(x); r[k][n] = float((PixelTrajectories(c, K=1).flow_field(1, 480, 640)[0] - gt).norm(dim=0)[v].mean())
                if k == "as is" and n == "official": w = c; ref = torch.where(it["valid"][:, None], it["flow"].flip(1), c)
            if q % 5 < 2: r[k]["gain"] = 1 - focus(e, w) / focus(e, ref)
        R.append(r); json.dump(R, open(out, "w"))
for k in ("as is", "ERASE", "KEEP"): G = [r[k]["gain"] for r in R if "gain" in r[k]]; print(f"{k:6s} 100Hz share {np.mean([r[k]['hz'] for r in R]):.2f} |", *(f"{n} {np.mean([r[k][n] for r in R]):.2f}" for n in N), f"| focus gain of wrong flow {np.mean(G):+.4f}, prefers wrong {sum(x > 0 for x in G)}/{len(G)}")
