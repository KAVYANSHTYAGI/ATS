"""EPE / AE / NPE of a checkpoint on the DSEC validation windows (also split into event and event-free pixels).

    python scripts/evaluate.py --ckpt RUN/best.pt --data DATA_ROOT/train [--max-windows 24] [--device cpu]
Accepts our checkpoints, the published Guo et al. (E2FAI) Lightning checkpoint and the official MotionPriorCMax U-Net weights (.pth state dict, mapped by order with
shape checks).
"""
import argparse
import csv
import json
import os

import torch

from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.data.registry import strided
from atl.eval import Accumulator, flow_errors
from atl.models import UNet
from atl.models.e2fai import load_e2fai
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in ck:                  # Guo et al.: own decoder and pooling, takes UN-normalised voxels
        return load_e2fai(path).to(device).eval(), 15, 1, "polynomial", None
    cfg = ck.get("config", {}) if "model" in ck else {}
    nb, K = cfg.get("num_bins", 15), cfg.get("K", 1)
    n_out = ck["model"]["outc.weight"].shape[0] if "model" in ck else 2 * K
    net = UNet(nb, n_out, cfg.get("base_channels", 64), flow_pool=cfg.get("flow_pool", 0), flow_channels=2 * K)
    if "model" in ck:
        net.load_state_dict(ck["model"])
    else:                                   # official weights: same layers in the same order, different names
        own = net.state_dict()
        assert len(ck) == len(own), f"{len(ck)} tensors in file, {len(own)} in our U-Net"
        for (name_in, v), name in zip(ck.items(), own):
            assert v.shape == own[name].shape, (name_in, name)
            own[name] = v
        net.load_state_dict(own)
    return net.to(device).eval(), nb, K, cfg.get("basis", "polynomial"), "mean_std"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seqs", nargs="+", default=VAL_SEQS)
    ap.add_argument("--max-windows", type=int)
    ap.add_argument("--csv", help="append one result row to this file (see scripts/collect_results.py)")
    ap.add_argument("--method", default="", help="method name for the csv row")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--split", default="val", help="split name for the csv row, e.g. val or night")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    net, nb, K, basis, norm = load_model(a.ckpt, dev)
    ds = strided(DSECFlowDataset(a.data, a.seqs, windows="gt"), a.max_windows)
    dl = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=4, collate_fn=collate)
    acc = {k: Accumulator() for k in ("all", "ev", "free")}
    with torch.no_grad():
        for batch in dl:
            ev = batch["events"].to(dev)
            H, W = ev.height, ev.width
            vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, nb, H, W, normalize=norm)
            pred = PixelTrajectories(net(vox)[:, :2 * K], K=K, basis_kind=basis).flow_field(1, H, W)
            gt, valid = batch["flow"].to(dev), batch["valid"].to(dev)
            occ = torch.zeros(1, H, W, dtype=torch.bool, device=dev)
            occ[ev.b, ev.xy[:, 1].round().long().clamp(0, H - 1), ev.xy[:, 0].round().long().clamp(0, W - 1)] = True
            for key, mask in (("all", valid), ("ev", valid & occ), ("free", valid & ~occ)):
                acc[key].add(flow_errors(pred, gt, mask))
    r = {k: v.result() for k, v in acc.items()}
    res = ({"windows": len(ds), **{k: round(float(v), 4) for k, v in r["all"].items()},
                      "EPE_event_px": round(float(r["ev"]["EPE"]), 4), "EPE_free_px": round(float(r["free"]["EPE"]), 4)})
    print(json.dumps(res))
    if a.csv:
        new_file = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["method", "split", "seed", "windows", "EPE", "AE", "3PE", "ckpt"])
            w.writerow([a.method, a.split, a.seed, res["windows"], res["EPE"], res["AE"], res["3PE"], a.ckpt])


if __name__ == "__main__":
    main()
