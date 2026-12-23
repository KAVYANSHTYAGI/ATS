"""N1: falsification tests of the noise-herding mechanism on real DSEC windows."""
import json, sys, numpy as np, torch
from atl.core.events import EventPacket
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import AnchoredExact
from atl.objectives import mpcm as M
from atl.ops import voxel_grid
data, off, ours, out = sys.argv[1:]
def net(p):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return n.eval()
no, nu = net(off), net(ours); knn = M.knn_indices; memo = {}
def focus(ev, c, key):
    M.knn_indices = lambda q, p, k: memo[key] if key in memo else memo.setdefault(key, knn(q, p, k))
    m = PixelTrajectories(c, K=1); return float(np.mean([float(M.MotionPriorCMaxLoss(t_ref=t, smooth_weight=0)(ev, m)["loss"]) for t in (.1, .3, .5, .7, .9)]))
def ats(ev, c, s):
    torch.manual_seed(s); return float(AnchoredExact(h=1.0, n_anchors=60_000, det_sources=True, anchor_margin=6)(ev, PixelTrajectories(c, K=1))["loss"])
def dc(c):      # tile field derivatives; c = (y, x)
    f = c[0][:, 2::4, 2::4]; dy = lambda a: (a[2:, 1:-1] - a[:-2, 1:-1]) / 8; dx = lambda a: (a[1:-1, 2:] - a[1:-1, :-2]) / 8
    r = lambda a: float((a ** 2).mean() ** .5); return r(dx(f[1]) + dy(f[0])), r(dx(f[0]) - dy(f[1]))
def flows(it):
    ev, v = it["events"], it["valid"][:, None]; x = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, 480, 640); a, b = no(x), nu(x); g = it["flow"].flip(1)
    epe = lambda c: float((PixelTrajectories(c, K=1).flow_field(1, 480, 640)[0] - it["flow"][0]).norm(dim=0)[it["valid"][0]].mean())
    return ev, a, torch.where(v, g, b), b, epe(a)
R = {"fail": [], "noise": []}; wild = []
with torch.no_grad():
    ds = DSECFlowDataset(data, ["zurich_city_09_a", "zurich_city_10_b"], windows="gt"); j = 0
    for i in range(7, len(ds), 37):
        ev, w, ref, b, e = flows(collate([ds[i]]))
        if e < 10: continue
        memo.clear(); wild.append(w); ev = ev.subsample(1_000_000, generator=torch.Generator().manual_seed(i))
        r = {"EPE": e, "div": [dc(w)[0], dc(ref)[0], dc(b)[0]], "curl": [dc(w)[1], dc(ref)[1], dc(b)[1]]}
        for k in (1, .5, .25, .1):
            s = ev.subsample(int(ev.n * k), generator=torch.Generator().manual_seed(1)); r[f"gain@{k}"] = 1 - focus(s, w, "w") / focus(s, ref, "r")
        p = torch.randperm(ev.n, generator=torch.Generator().manual_seed(2)); t, o = torch.sort(ev.t[p])
        sh = EventPacket(ev.xy[o], t, ev.p[o], ev.b, 1, 480, 640); r["gain_shuffled"] = 1 - focus(sh, w, "w") / focus(sh, ref, "r")
        R["fail"].append(r); print({k: np.round(v, 3).tolist() for k, v in r.items()}, flush=True)
        if len(wild) == 12: break
    ds = DSECFlowDataset(data, VAL_SEQS, windows="gt")
    for q in range(8):
        ev, good, _, _, _ = flows(collate([ds[int((q + .4) * len(ds) / 8)]])); ev = ev.subsample(600_000, generator=torch.Generator().manual_seed(q)); w = wild[q]; memo.clear(); r = {}
        for lam in (0, 1, 2, 4):
            g = torch.Generator().manual_seed(100 * q + lam); n = 2 * lam * 480 * 640
            t = torch.cat([ev.t, torch.rand(n, generator=g)]); o = torch.argsort(t)
            x = torch.cat([ev.xy, torch.rand(n, 2, generator=g) * torch.tensor([639., 479.])]); p = torch.cat([ev.p, torch.where(torch.arange(n) % 2 == 0, 1., -1.)])
            z = EventPacket(x[o], t[o], p[o], torch.zeros(len(t), dtype=torch.long), 1, 480, 640)
            r[lam] = [1 - focus(z, w, "w") / focus(z, good, "g"), ats(z, good, q) - ats(z, w, q)]
        R["noise"].append(r); print("noise", {k: np.round(v, 4).tolist() for k, v in r.items()}, flush=True)
json.dump(R, open(out, "w")); F = R["fail"]
print("a) div official > 2x ref:", sum(f["div"][0] > 2 * f["div"][1] for f in F), "/", len(F), " mean div", np.mean([f["div"] for f in F], 0).round(3), "curl", np.mean([f["curl"] for f in F], 0).round(3))
print("b) mean gain", {k: round(float(np.mean([f[f"gain@{k}"] for f in F])), 4) for k in (1, .5, .25, .1)})
print("c) gain shuffled", round(float(np.mean([f["gain_shuffled"] for f in F])), 4))
for l in (0, 1, 2, 4): v = np.array([r[l] for r in R["noise"]]); print(f"d) noise {l}: MPCM gain of wrong flow {v[:,0].mean():+.4f}, prefers wrong {int((v[:,0]>0).sum())}/8 | ATS prefers wrong {int((v[:,1]>0).sum())}/8 (margin {v[:,1].mean():+.4f})")
