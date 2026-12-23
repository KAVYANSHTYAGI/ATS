"""G1: official MotionPriorCMax weights and ours on labelled sequences outside both training sets."""
import importlib.util, json, sys
import numpy as np, torch
from atl.data.dsec import DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
data, off, ours, offcode, out, n = sys.argv[1:7]; n = int(n)
spec = importlib.util.spec_from_file_location("offvox", offcode); ov = importlib.util.module_from_spec(spec); spec.loader.exec_module(ov)
OV = ov.VoxelGrid((15, 480, 640), norm_type="mean_std", quantile=0)
def net(p):
    m = UNet(15, 2, 64); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return m.eval()
no, nu = net(off), net(ours)
SEQ = ["zurich_city_01_a", "zurich_city_09_a", "zurich_city_10_a", "zurich_city_10_b"]
class DS(DSECFlowDataset):
    def __getitem__(self, i):
        it = super().__getitem__(i); k = int(np.searchsorted(self.cum, i, side="right") - 1); s = self.seqs[k]
        e = s.slicer.get_events(*map(int, s.win[i - int(self.cum[k])]))          # official: all events, time normalised by first/last
        xy = s.rectify_map[e["y"].astype(np.int64), e["x"].astype(np.int64)].astype(np.float32)
        t = (e["t"] - e["t"][0]).astype("float32"); t = t / t[-1]
        it["ov"] = OV.convert({"p": torch.from_numpy(e["p"].astype("float32")), "t": torch.from_numpy(t), "x": torch.from_numpy(xy[:, 0].copy()), "y": torch.from_numpy(xy[:, 1].copy())})
        return it
ds = DS(data, SEQ, windows="gt"); idx = [int((j + .5) * len(ds) / n) for j in range(n)]
rows = []
with torch.no_grad():
    for it in torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=1, num_workers=3, collate_fn=lambda b: b[0]):
        b = collate([it]); ev, gt, v = b["events"], b["flow"][0], b["valid"][0]
        vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, 480, 640); r = {"seq": it["seq"], "events": ev.n}
        for name, m, x in (("official, our voxels", no, vox), ("official, their voxels", no, it["ov"][None]), ("ours", nu, vox)):
            e = (PixelTrajectories(m(x), K=1).flow_field(1, 480, 640)[0] - gt).norm(dim=0)[v]
            r[name] = [float(e.mean()), float(e.median()), float((e > 3).float().mean() * 100)]
        z = gt.norm(dim=0)[v]; r["zero"] = [float(z.mean()), float(z.median()), float((z > 3).float().mean() * 100)]
        rows.append(r)
        if len(rows) % 50 == 0: json.dump(rows, open(out, "w")); print(len(rows), flush=True)
json.dump(rows, open(out, "w"))
for q in SEQ + ["all"]:
    R = [r for r in rows if q in ("all", r["seq"])]
    for k in ("official, our voxels", "official, their voxels", "ours", "zero"):
        a = np.array([r[k] for r in R]); print(f"{q:17s} n={len(R):3d} {k:24s} mean EPE {a[:,0].mean():7.2f}  median over windows {np.median(a[:,0]):6.2f}  median-pixel {np.median(a[:,1]):5.2f}  3PE {a[:,2].mean():5.1f}%")
print("ours better in", sum(r["ours"][0] < r["official, their voxels"][0] for r in rows), "/", len(rows))
