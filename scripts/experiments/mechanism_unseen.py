"""T1b (symmetric): each network vs the same network with GT pasted in at labelled pixels.  Do alignment losses prefer the true motion on real DSEC windows?  (CPU or GPU; no training.)"""
import argparse, json
import numpy as np
import torch
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.data.registry import strided
from atl.eval import flow_errors, Accumulator
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import AnchoredExact, Sharpness
from atl.objectives import mpcm as M
from atl.ops import voxel_grid

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--official", required=True); ap.add_argument("--ats", required=True)
ap.add_argument("--windows", type=int, default=24); ap.add_argument("--max-events", type=int, default=1_000_000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def net(path):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return n.to(dev).eval()


_knn, cache = M.knn_indices, {}
M.knn_indices = lambda q, p, k, **kw: cache["i"] if "i" in cache else cache.setdefault("i", _knn(q, p, k, **kw))
official, ours = net(a.official), net(a.ats)
ds = strided(DSECFlowDataset(a.data, ["zurich_city_09_a", "zurich_city_10_b"], windows="gt"), a.windows)
rows = []
for w in range(len(ds)):
    batch = collate([ds[w]]); full = batch["events"].to(dev)
    gt, valid = batch["flow"].to(dev), batch["valid"].to(dev)
    with torch.no_grad():
        vox = voxel_grid(full.xy, full.t, full.p, full.b, 1, 15, 480, 640)
        c_off, c_ats = official(vox), ours(vox)
        c_gt = torch.where(valid[:, None], gt.flip(1), c_off)               # coefficients are (y, x)
        g = gt.flip(1); v = valid[:, None]
        motions = {"official": c_off, "official+GT": torch.where(v, g, c_off), "ours": c_ats, "ours+GT": torch.where(v, g, c_ats)}
        ev = full.subsample(a.max_events, generator=torch.Generator().manual_seed(w))
        for name, c in motions.items():
            m = PixelTrajectories(c, K=1); cache.clear()
            acc = Accumulator(); acc.add(flow_errors(m.flow_field(1, 480, 640), gt, valid))
            torch.manual_seed(1000 + w)
            r = {"window": w, "seq": batch["seqs"][0], "events": full.n, "motion": name, "EPE": float(acc.result()["EPE"]),
                 "ATS": float(AnchoredExact(h=1.0, n_anchors=100_000, det_sources=True, anchor_margin=6)(ev, m)["loss"]),
                 "MPCM focus": float(np.mean([float(M.MotionPriorCMaxLoss(t_ref=t, smooth_weight=0)(ev, m)["loss"])
                                              for t in (.1, .3, .5, .7, .9)])),
                 "CMax var": float(Sharpness("variance", t_ref=0.0)(ev, m)["loss"]),
                 "CMax multi-ref": float(Sharpness("variance", t_ref=[0., .5, 1.])(ev, m)["loss"])}
            rows.append(r)
    json.dump(rows, open(a.out, "w")); print("window", w, "done", flush=True)

W = sorted({r["window"] for r in rows}); T = {(r["window"], r["motion"]): r for r in rows}
print("mean EPE", {n: round(float(np.mean([T[w, n]["EPE"] for w in W])), 2) for n in motions})
for L in ("ATS", "MPCM focus", "CMax var", "CMax multi-ref"):
    print(f"{L:15s}", {n: f"{sum(T[w, n + '+GT'][L] < T[w, n][L] for w in W)}/{len(W)}" for n in ("official", "ours")})
