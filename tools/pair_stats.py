"""Workload statistics of the exact ATS pair kernel on real windows (CPU only; counts, not timings).

For each window: network forward with the given checkpoint, build the pair plan exactly as training does, and count
how many (anchor, source) candidates the kernel visits versus how many lie inside the cut radius.
"""
import argparse, json, math
import torch
import yaml
from atl.data.dsec import DSECFlowDataset, collate
from atl.models.unet import UNet
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
from atl.ops.functional import build_pair_plan

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--seq", default="thun_00_a")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--h", type=float, nargs="+", default=[3.0, 1.0])
ap.add_argument("--n-probe", type=int, default=4000)
ap.add_argument("--windows", type=int, default=2)
a = ap.parse_args()

ds = DSECFlowDataset(a.data, [a.seq], windows="images", max_events=None)
model = UNet(15, 2, 64).eval()
model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"])
g = torch.Generator().manual_seed(0)
for w in range(a.windows):
    batch = collate([ds[(w + 1) * len(ds) // (a.windows + 1)]], H=480, W=640)
    ev = batch["events"]
    with torch.no_grad():
        vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, 480, 640)
        mot = PixelTrajectories(model(vox), K=1, detach_origin=True)
        v = mot.velocity(ev.xy, ev.t, ev.b)
    speed = v.norm(dim=1)
    q = torch.quantile(speed[::max(1, ev.n // 100000)], torch.tensor([0.5, 0.99, 0.999]))
    for h in a.h:
        hk = math.sqrt(h * h + 1 / 12)
        idx = torch.randperm(ev.n, generator=g)[: a.n_probe].sort().values
        p = build_pair_plan(ev.xy, ev.t, v, ev.b, 1, 480, 640, idx, hk, 1.0, 3.0, 16)
        cell = max(3 * hk + float(speed.max()) / 32 + 1e-3, 1.0)
        per = p.cell_start[1:] - p.cell_start[:-1]
        visited, kept = 0, 0
        for i in range(idx.numel()):
            gi, cx, cy = p.anc_cell[i].tolist()
            ks = []
            for yy in range(max(cy - 1, 0), min(cy + 1, p.GH - 1) + 1):
                base = (gi * p.GH + yy) * p.GW
                k0 = int(p.cell_start[base + max(cx - 1, 0)]); k1 = int(p.cell_start[base + min(cx + 1, p.GW - 1) + 1])
                ks.append((k0, k1))
            visited += sum(k1 - k0 for k0, k1 in ks)
            c = float(p.slice_c[gi % p.S])
            for k0, k1 in ks:
                r = p.anc_x[i] - (p.src_y[k0:k1] + p.src_v[k0:k1] * (p.anc_t[i] - c))
                kept += int(((r * r).sum(1) <= (3 * hk) ** 2).sum())
        print(json.dumps({"window": w, "events": ev.n, "h": h, "speed_p50_p99_p999": [round(x, 1) for x in q.tolist()],
                          "speed_max": round(float(speed.max()), 1), "cell_px": round(cell, 1),
                          "source_copies_per_event": round(p.src_id.numel() / ev.n, 1),
                          "visited_per_anchor": round(visited / idx.numel()),
                          "inside_cut_per_anchor": round(kept / idx.numel()),
                          "pairs_per_window_1e9": round(visited / idx.numel() * ev.n / 1e9, 1)}), flush=True)
