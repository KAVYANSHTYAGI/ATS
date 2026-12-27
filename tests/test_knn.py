"""The MPCM neighbour search must run on KeOps on a GPU: the torch fallback is correct but needs > 60 GB for a full batch."""
import pytest
import torch

from atl.objectives import mpcm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_keops_matches_brute_force(monkeypatch):
    assert mpcm._HAS_KEOPS, "pykeops cannot be imported: source scripts/env.sh, then run  python -c 'import pykeops.torch'"
    g = torch.Generator().manual_seed(0)
    q = (torch.rand(3000, 2, generator=g) * 100).cuda()
    p = (torch.rand(2, 3, 5000, 2, generator=g) * 100).cuda()

    def distances(idx):          # compare distances, not indices: ties may be ordered differently
        near = torch.gather(p[:, :, None].expand(-1, -1, len(q), -1, -1), 3, idx[..., None].expand(-1, -1, -1, -1, 2))
        return (near - q[None, None, :, None]).norm(dim=-1).sort(-1).values

    fast = distances(mpcm.knn_indices(q, p, 32))
    monkeypatch.setattr(mpcm, "_HAS_KEOPS", False)
    slow = distances(mpcm.knn_indices(q, p, 32))
    assert torch.allclose(fast, slow, atol=1e-3, rtol=0)
