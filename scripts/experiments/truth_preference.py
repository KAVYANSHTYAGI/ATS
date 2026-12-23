"""T1: do alignment losses prefer the true motion on real DSEC windows?  (CPU or GPU; no training.)"""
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
ds = strided(DSECFlowDataset(a.data, VAL_SEQS, windows="gt"), a.windows)
rows = []
for w in range(len(ds)):
    batch = collate([ds[w]]); full = batch["events"].to(dev)
    gt, valid = batch["flow"].to(dev), batch["valid"].to(dev)
    with torch.no_grad():
        vox = voxel_grid(full.xy, full.t, full.p, full.b, 1, 15, 480, 640)
        c_off, c_ats = official(vox), ours(vox)
        c_gt = torch.where(valid[:, None], gt.flip(1), c_off)               # coefficients are (y, x)
        motions = {"zero": 0 * c_off, "official": c_off, "ats": c_ats, "half": 0.5 * (c_off + c_gt)}
        for s in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
            motions[f"gt*{s}"] = torch.where(valid[:, None], s * c_gt, c_off)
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

rank = lambda v: np.argsort(np.argsort(v))
W = sorted({r["window"] for r in rows}); T = {(r["window"], r["motion"]): r for r in rows}
names = list(dict.fromkeys(r["motion"] for r in rows)); scales = [n for n in names if n.startswith("gt*")]
print("mean EPE:", {n: round(np.mean([T[w, n]["EPE"] for w in W]), 2) for n in names})
for L in ("ATS", "MPCM focus", "CMax var", "CMax multi-ref"):
    pref = lambda x: np.mean([T[w, "gt*1.0"][L] < T[w, x][L] for w in W])
    rho = np.mean([np.corrcoef(rank([T[w, n][L] for n in names]), rank([T[w, n]["EPE"] for n in names]))[0, 1] for w in W])
    best = [float(min(scales, key=lambda n: T[w, n][L])[3:]) for w in W]
    print(f"{L:15s} prefers GT over official {pref('official'):.2f}  over ats {pref('ats'):.2f}  over zero {pref('zero'):.2f}"
          f"  official over ats {np.mean([T[w,'official'][L] < T[w,'ats'][L] for w in W]):.2f}  Spearman {rho:.2f}"
          f"  best scale mean {np.mean(best):.3f} median {np.median(best):.2f}")
