"""S1 stress test of the tile-by-tile mixing of two networks (T2c), with an older third network.  Result: claim not kept."""
import argparse, json
import numpy as np
import torch
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.objectives import AnchoredExact
from atl.objectives import mpcm as M
from atl.objectives.base import sobel
from atl.ops import voxel_grid

ap = argparse.ArgumentParser()
for k in ("--data", "--official", "--ats", "--out"): ap.add_argument(k, required=True)
ap.add_argument("--ats2", required=True); ap.add_argument("--windows", type=int, default=24); ap.add_argument("--tile", type=int, default=32)
a = ap.parse_args(); H, W, T = 480, 640, a.tile
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def net(p):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return n.to(dev).eval()


nets = [net(a.official), net(a.ats), net(a.ats2)]
ds = DSECFlowDataset(a.data, VAL_SEQS, windows="gt"); step = len(ds) / a.windows
TREF = (.1, .3, .5, .7, .9); nty, ntx = H // T, W // T
pool = lambda im: torch.nn.functional.avg_pool2d(im[None, None], T)[0, 0]


def ats_map(ev, m, seed):
    torch.manual_seed(seed)
    ls, idx = AnchoredExact(h=1.0, n_anchors=300_000, det_sources=True, anchor_margin=6).log_scores(ev, m)
    p = m.origin(ev.xy[idx], ev.t[idx], ev.b[idx])
    k = (p[:, 1] / T).long().clamp(0, nty - 1) * ntx + (p[:, 0] / T).long().clamp(0, ntx - 1)
    n = torch.bincount(k, minlength=nty * ntx); s = torch.zeros(nty * ntx, device=dev).index_add_(0, k, ls)
    return (s / n.clamp(min=1)).view(nty, ntx), n.view(nty, ntx)


def ats_corrected(ev, m, seed, K=16, T=T):
    nty, ntx = -(-H // T), -(-W // T)
    """Theorem F3(c): (1/M) sum over anchors in the patch of log q, minus the mass q puts in the patch."""
    from atl.objectives.ats import visible_fraction
    torch.manual_seed(seed)
    idx = torch.sort(torch.randperm(ev.n)[:300_000]).values
    noise = torch.randn(idx.numel(), 2); h = 1.0; hk = (h * h + 1 / 12) ** .5
    from atl.ops import ats_pair_sums, window_counts
    v = m.velocity(ev.xy, ev.t, ev.b); cnt = torch.bincount((ev.t * K).long().clamp(0, K - 1), minlength=K).float() / ev.n
    pos = lambda j: ev.xy + v * ((j + .5) / K - ev.t)[:, None]
    vis = lambda p: (p[:, 0] >= -.5) & (p[:, 0] < W - .5) & (p[:, 1] >= -.5) & (p[:, 1] < H - .5)
    e = sum(cnt[j] * vis(pos(j)) for j in range(K)); w = torch.where(e > 0, 1 / e.clamp(min=1e-3), 0 * e)
    xa = ev.xy[idx] + hk * noise
    S = ats_pair_sums(ev.xy, ev.t, v, ev.b, 1, H, W, idx, hk, 1.0, 3.0, 16, anchor_xy=xa, src_w=w)
    q = S / (window_counts(ev.t, ev.b, idx, 1.0).clamp(min=1) * 2 * 3.141592653589793 * hk ** 2)
    ls = torch.log(1e-2 / (H * W) + q)
    def tile(p):
        ok = (p[:, 0] >= -.5) & (p[:, 0] < W - .5) & (p[:, 1] >= -.5) & (p[:, 1] < H - .5)
        return ok, (p[:, 1] / T).floor().long().clamp(0, nty - 1) * ntx + (p[:, 0] / T).floor().long().clamp(0, ntx - 1)
    ok, k = tile(xa); s = torch.zeros(nty * ntx).index_add_(0, k[ok], ls[ok]) / idx.numel()
    mass = torch.zeros(nty * ntx)
    for j in range(K):
        ok, k = tile(ev.xy + v * ((j + .5) / K - ev.t)[:, None])
        mass.index_add_(0, k[ok], w[ok] * cnt[j] / ev.n)
    return (s - mass).view(nty, ntx), float(mass.sum()), s.view(nty, ntx), mass.view(nty, ntx)


def iwe_maps(ev, m):
    L = M.MotionPriorCMaxLoss(); g = v = 0
    keep, M.knn_indices = M.knn_indices, None
    memo = {}
    M.knn_indices = lambda q, p, k: memo["i"] if "i" in memo else memo.setdefault("i", keep(q, p, k))
    for t in TREF:
        tr = torch.tensor(t, device=dev); lut, edges = L.lut_flow(m, H, W, tr)
        b = (torch.searchsorted(edges, ev.t.contiguous()) - 1).clamp(0, 14)
        warped = ev.xy + lut[ev.b, b, (ev.xy[:, 1] / 4).long().clamp(0, H // 4 - 1), (ev.xy[:, 0] / 4).long().clamp(0, W // 4 - 1)]
        I = M.official_iwe(ev, warped, tr, True, True, 1.0); gx, gy = sobel(I)
        g = g + pool((gx.abs() + gy.abs()).sum(0)) / 5
        J = I.sum(0); v = v + (pool(J ** 2) - pool(J) ** 2) / 5
    M.knn_indices = keep
    return g, v


rows, mb = [], []
for w in range(a.windows):
    batch = collate([ds[int((w + 0.75) * step)]]); full = batch["events"].to(dev)
    gt, val = batch["flow"].to(dev)[0], batch["valid"].to(dev)[0]
    ev = full.subsample(1_000_000, generator=torch.Generator().manual_seed(w))
    with torch.no_grad():
        vox = voxel_grid(full.xy, full.t, full.p, full.b, 1, 15, H, W)
        cs = [n(vox) for n in nets]; ms = [PixelTrajectories(c, K=1) for c in cs]
        err = [(m.flow_field(1, H, W)[0] - gt).norm(dim=0) for m in ms]
        A = [ats_map(ev, m, 500 + w) for m in ms[:2]]; I = [iwe_maps(ev, m) for m in ms[:2]]
        def e(pick, t=T, o=1):
            u = pick.repeat_interleave(t, 0).repeat_interleave(t, 1)[:H, :W]
            return float(torch.where(u, err[o], err[0])[val].mean())
        ok = (A[0][1] >= 50) & (A[1][1] >= 50); C = {t: [ats_corrected(ev, m, 900 + w, T=t) for m in ms] for t in (16, 32, 64)}
        c = C[32]; F = [m.flow_field(1, H, W)[0] for m in ms]; mag = [pool(f.norm(dim=0)) for f in F]
        r = {"window": w, "seq": batch["seqs"][0], "mass": c[0][1], "official": float(err[0][val].mean()), "ours": float(err[1][val].mean()),
             "PRIMARY": e(c[1][0] > c[0][0]), "tile16": e(C[16][1][0] > C[16][0][0], 16), "tile64": e(C[64][1][0] > C[64][0][0], 64),
             "log_only": e(c[1][2] > c[0][2]), "mass_only": e(c[1][3] < c[0][3]), "naive": e(ok & (A[1][0] > A[0][0])),
             "focus": e(ok & (I[1][0] > I[0][0])), "var": e(ok & (I[1][1] > I[0][1])), "small_flow": e(mag[1] < mag[0]),
             "average": float(((F[0] + F[1]) / 2 - gt).norm(dim=0)[val].mean()),
             "older": float(err[2][val].mean()), "PRIMARY_older": e(c[2][0] > c[0][0], 32, 2),
             "average_older": float(((F[0] + F[2]) / 2 - gt).norm(dim=0)[val].mean()),
             "oracle": e(pool(torch.where(val, err[1], 0 * err[1])) < pool(torch.where(val, err[0], 0 * err[0])))}
    rows.append(r); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    if False:
        def grad(f):
            c = cs[0].detach().clone().requires_grad_(True); L = f(PixelTrajectories(c, K=1, detach_origin=True)); L.backward()
            return float(L.detach()), c.grad.flatten().double()
        ats = lambda n: lambda m: AnchoredExact(h=1.0, n_anchors=n, det_sources=True, anchor_margin=6)(ev, m)["loss"]
        foc = lambda x: lambda m: M.MotionPriorCMaxLoss(t_ref=0.5, smooth_weight=0)(x, m)["loss"]
        out = {"window": w}
        for name, fu, fs in (("ATS", ats(None), lambda k: ats(ev.n // 10)), ("MPCM", foc(ev), lambda k: foc(ev.subsample(ev.n // 10)))):
            L0, g0 = grad(fu); q = [grad(fs(k)) for k in range(4)]
            out[name + "_ratio"] = float(np.mean([x[0] for x in q])) / L0
            out[name + "_cos"] = float(np.mean([float(x[1] @ g0 / (x[1].norm() * g0.norm())) for x in q]))
        mb.append(out); print(out, flush=True)
    json.dump({"fusion": rows, "minibatch": mb}, open(a.out, "w"))
K = [k for k in rows[0] if k not in ("window", "seq", "mass")]; f = {k: np.array([r[k] for r in rows]) for k in K}
print("mass range", min(r["mass"] for r in rows), max(r["mass"] for r in rows))
for k in K:
    d = f["PRIMARY"] - f[k]; base = np.minimum(f["official"], f["older" if "older" in k else "ours"])
    print(f"{k:14s} mean {f[k].mean():.3f}  beats both nets {np.mean(f[k] < base):.2f}  PRIMARY better in {int((d < 0).sum())}/24  diff {d.mean():+.3f}")
