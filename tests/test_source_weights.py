"""Weighted pair sums (source-side exposure) against brute force, on the CPU kernel and, if present, the CUDA kernel."""
import pytest
import torch

from atl.ops import ats_pair_sums
from atl.ops import reference as ref


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))])
@pytest.mark.parametrize("h", [1.0, 4.0])
def test_weighted_sums(dev, h):
    torch.manual_seed(1)
    n, H, W, m = 3000, 60, 80, 600
    b = torch.sort(torch.randint(0, 2, (n,))).values.to(dev); t = torch.rand(n).to(dev)
    x = (torch.rand(n, 2) * torch.tensor([W - 1.0, H - 1.0])).to(dev); v = (25 * torch.randn(n, 2)).to(dev)
    w = (1 + 3 * torch.rand(n)).to(dev); a = torch.sort(torch.randperm(n)[:m]).values.to(dev)
    xa = x[a] + h * torch.randn(m, 2).to(dev); c = torch.rand(m).to(dev); out = []
    for f in (lambda u: ats_pair_sums(x, t, u, b, 2, H, W, a, h, 1.0, anchor_xy=xa, src_w=w),
              lambda u: ref.ats_pair_sums(x, t, u, b, a, h, 1.0, 3.0, anchor_xy=xa, src_w=w, frame=(H, W))):
        u = v.clone().requires_grad_(True); s = f(u); (c * torch.log(1e-2 + s)).sum().backward(); out.append((s.detach(), u.grad))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-2, rtol=1e-3)
    assert (out[0][1] - out[1][1]).norm() < 5e-3 * out[1][1].norm()
