"""The RAM cache must hand the trainer exactly the data the streaming loader would (speed-only change)."""
import shutil
from pathlib import Path

import pytest
import torch

from atl.data.dsec import DSECFlowDataset, collate
from atl.data.ram_cache import RamBatchLoader, build_ram_cache
from atl.core.events import EventPacket

ROOT = Path(__file__).resolve().parents[1] / "data/dsec/train"
pytestmark = pytest.mark.skipif(not (ROOT / "thun_00_a/.done").exists(), reason="DSEC thun_00_a not downloaded")


def _same(a: EventPacket, b: EventPacket):
    assert a.batch_size == b.batch_size and a.n == b.n
    for f in ("xy", "t", "p", "b"):
        assert torch.equal(getattr(a, f).cpu(), getattr(b, f).cpu()), f
    assert torch.equal(a.duration.cpu(), b.duration.cpu())


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_cached_batches_equal_streaming(tmp_path, device):
    ds = DSECFlowDataset(str(ROOT), ["thun_00_a"], windows="images")
    sub = torch.utils.data.Subset(ds, [0, 7, 30, 61])
    root = build_ram_cache(sub, 480, 640, root=str(tmp_path), nproc=2)
    assert build_ram_cache(sub, 480, 640, root=str(tmp_path)) == root          # second call re-uses the cache
    dl = RamBatchLoader(root, batch_size=2, H=480, W=640, device=device, seed=3)
    assert len(dl) == 2
    seen = []
    for batch in dl:
        ids = [int(i) for i in batch["file_index"]]
        seen += ids
        ref = collate([ds[i] for i in ids], H=480, W=640)["events"]
        _same(batch["events"], ref)
        assert batch["events"].xy.device.type == device
    assert sorted(seen) == [0, 7, 30, 61]                                       # every window exactly once per epoch
    shutil.rmtree(root)


def test_gpu_subsample_is_a_sorted_uniform_subset():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    n, k, draws = 100000, 9000, 300
    t = torch.arange(n, device="cuda", dtype=torch.float32) / n               # event id is recoverable from t
    ev = EventPacket(torch.randn(n, 2, device="cuda"), t, torch.ones(n, device="cuda"),
                     torch.zeros(n, dtype=torch.long, device="cuda"), 1, 8, 8, torch.ones(1, device="cuda"))
    hits = torch.zeros(n, device="cuda", dtype=torch.float64)
    for _ in range(draws):
        s = ev.subsample(k, on_device=True)
        assert s.n == k and bool((s.t[1:] > s.t[:-1]).all())                  # k distinct events, order preserved
        hits[(s.t * n).round().long()] += 1
    assert float(hits.sum()) == draws * k
    # uniform inclusion: every quarter of the event range is selected with probability k/n (sd of a block mean ~0.15%)
    for blk in hits.view(4, -1).mean(1) / draws:
        assert abs(float(blk) - k / n) < 0.01 * k / n * 2
