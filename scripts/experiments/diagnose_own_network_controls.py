"""D1 controls: as diagnose_own_network.py, with other visibility and margin settings, to see which one causes the preference."""
import sys, json, torch, numpy as np
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.data.registry import strided
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import AnchoredExact
from atl.ops import voxel_grid
data, off, ats, out = sys.argv[1:]
def net(p):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return n.eval()
nets = net(off), net(ats)
ds = strided(DSECFlowDataset(data, VAL_SEQS, windows="gt"), 24)
V = {f"{v}_m{m}_h{h:g}": dict(visibility=v, anchor_margin=m, h=h) for h in (1., 3.) for v, m in ((True, 0), ("source", 6), (False, 0))}
rows = []
with torch.no_grad():
    for w in range(24):
        b = collate([ds[w]]); f = b["events"]; val = b["valid"][:, None]; g = b["flow"].flip(1)
        vox = voxel_grid(f.xy, f.t, f.p, f.b, 1, 15, 480, 640); co, ca = (n(vox) for n in nets)
        ev = f.subsample(400_000, generator=torch.Generator().manual_seed(w)); del f, vox
        mo = {"ours": ca, "ours+GT": torch.where(val, g, ca), "ours+official": torch.where(val, co, ca), "official": co, "official+GT": torch.where(val, g, co)}
        for k, kw in V.items():
            r = {"w": w, "variant": k}
            for n, c in mo.items():
                torch.manual_seed(w); r[n] = float(AnchoredExact(n_anchors=60_000, det_sources=True, **kw)(ev, PixelTrajectories(c, K=1))["loss"])
            rows.append(r)
        json.dump(rows, open(out, "w")); print("window", w, flush=True)
print(f"{'variant':18s} ours: GT better | seam ctrl: GT better than official patch | official: GT better | mean diff ours")
for k in V:
    R = [r for r in rows if r["variant"] == k]; c = lambda a, d: f"{sum(r[a] < r[d] for r in R)}/{len(R)}"
    print(f"{k:18s} {c('ours+GT','ours')} | {c('ours+GT','ours+official')} | {c('official+GT','official')} | {np.mean([r['ours+GT']-r['ours'] for r in R]):+.5f}")
