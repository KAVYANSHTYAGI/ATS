"""FL1: is 100 Hz mains flicker what breaks the sharpness-trained network?"""
import sys, numpy as np, torch
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.motion import PixelTrajectories
from atl.ops import voxel_grid
data, off, ours = sys.argv[1:]; H, W, T = 480, 640, 16; nt = (H // T) * (W // T)
def net(p):
    n = UNet(15, 2, 64); n.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"]); return n.eval()
no, nu = net(off), net(ours); pool = lambda a: torch.nn.functional.avg_pool2d(a[None, None], T)[0, 0].flatten()
def auc(s, y): r = np.argsort(np.argsort(s)) + 1; n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())
def tiles(ds, n, ph):
    out = []
    with torch.no_grad():
        for q in range(n):
            it = collate([ds[int((q + ph) * len(ds) / n)]]); ev, gt, v = it["events"], it["flow"][0], it["valid"][0]; ms = float(ev.duration[0]) * 1000; B = int(round(ms))
            k = (ev.xy[:, 1] / T).long().clamp(0, H // T - 1) * (W // T) + (ev.xy[:, 0] / T).long().clamp(0, W // T - 1)
            h = torch.zeros(nt * B).index_add_(0, k * B + (ev.t * B).long().clamp(0, B - 1), ev.p).view(nt, B)
            P = torch.fft.rfft(h - h.mean(1, keepdim=True), dim=1).abs() ** 2; f = torch.arange(P.shape[1]) * 1000. / B; tot = P[:, 1:].sum(1).clamp(min=1e-9)
            band = lambda c: P[:, (f >= c - 10.5) & (f <= c + 10.5)].sum(1) / tot
            x = voxel_grid(ev.xy, ev.t, ev.p, ev.b, 1, 15, H, W); fr = pool(v.float()); e = [pool(torch.where(v, (PixelTrajectories(m(x), K=1).flow_field(1, H, W)[0] - gt).norm(dim=0), 0 * gt[0])) / fr.clamp(min=.01) for m in (no, nu)]
            c = torch.bincount(k, minlength=nt).float() / T ** 2; ok = (fr > .2) & (c > .2)
            out.append(torch.stack([*e, c, band(100.), band(70.), band(130.)], -1)[ok])
    return torch.cat(out).numpy()
r = tiles(DSECFlowDataset(data, ["zurich_city_09_a", "zurich_city_10_a", "zurich_city_10_b"], windows="gt"), 40, .25); d = tiles(DSECFlowDataset(data, VAL_SEQS, windows="gt"), 40, .25)
bad = r[:, 0] > 10; print("tiles", len(r), "fail", round(bad.mean(), 3), "| val fail", round((d[:, 0] > 10).mean(), 4))
for j, k in ((3, "100 Hz"), (4, "70 Hz"), (5, "130 Hz"), (2, "density")): print(k, "AUC", round(auc(r[:, j], bad), 3), "median bad/good", np.median(r[bad, j]).round(3), np.median(r[~bad, j]).round(3), "val", np.median(d[:, j]).round(3))
top = r[r[:, 2] >= np.quantile(r[:, 2], .8)]; q = np.quantile(top[:, 3], [1 / 3, 2 / 3]); lo, hi = top[top[:, 3] <= q[0]], top[top[:, 3] >= q[1]]
print("densest quintile: fail rate low index %.3f, high index %.3f" % ((lo[:, 0] > 10).mean(), (hi[:, 0] > 10).mean()))
F = lambda a: a[:, 3] > .5
print("flickering tiles (>50%% power at 100 Hz): unseen %.3f, val %.3f" % (F(r).mean(), F(d).mean()))
for n, a in (("flickering", r[F(r)]), ("not flickering", r[~F(r)])): print(f"{n:15s} n={len(a)} EPE official {a[:,0].mean():7.2f} ours {a[:,1].mean():6.2f} | fail official {(a[:,0]>10).mean():.3f} ours {(a[:,1]>10).mean():.3f}")
