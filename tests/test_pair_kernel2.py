"""v2 CUDA pair kernel against the brute-force reference: value and gradient, including fast outliers and tau < 1."""
import pytest
import torch

from atl.ops import ats_pair_sums, ext_supports
from atl.ops import reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("h,tau,batches", [(1.0, 1.0, 1), (3.0, 1.0, 2), (2.0, 0.3, 2)])
def test_matches_reference(h, tau, batches):
    torch.manual_seed(0)
    n, H, W, m = 4000, 60, 80, 700
    b = torch.sort(torch.randint(0, batches, (n,))).values.cuda()
    t = torch.rand(n).cuda()
    x = (torch.rand(n, 2) * torch.tensor([W - 1.0, H - 1.0])).cuda()
    v = (6 * torch.randn(n, 2)).cuda()
    v[::200] *= 30                                             # fast tier
    anchors = torch.sort(torch.randperm(n)[:m]).values.cuda()
    xa = x[anchors] + h * torch.randn(m, 2).cuda()
    xa[:5] += 500.0                                            # isolated anchors: empty sum
    w = torch.rand(m).cuda()
    res = []
    for f in (lambda u: ats_pair_sums(x, t, u, b, batches, H, W, anchors, h, tau, anchor_xy=xa),
              lambda u: ref.ats_pair_sums(x, t, u, b, anchors, h, tau, 3.0, anchor_xy=xa)):
        u = v.clone().requires_grad_(True)
        s = f(u)
        (w * torch.log(1e-3 + s)).sum().backward()
        res.append((s.detach(), u.grad))
    (s1, g1), (s0, g0) = res
    assert torch.allclose(s1, s0, atol=2e-3, rtol=1e-4)
    assert (g1 - g0).norm() <= 2e-3 * g0.norm()
