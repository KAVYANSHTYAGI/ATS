"""Two-process (gloo, CPU) training through the chunked loss: the ranks must end with identical weights."""
import sys

import torch
import torch.distributed as dist

from atl.train import TrainConfig, Trainer

cfg = TrainConfig(dataset="synthetic", base_channels=8, batch_size=2, num_workers=0, epochs=1, max_steps=2,
                  accum_steps=2, loss_chunk=1, val_every=1, log_every=1, detach_origin=True, out_dir=sys.argv[1],
                  loss={"name": "ats_exact", "n_anchors": 500, "h": 2.0, "det_sources": True, "tv_weight": 0.003})
tr = Trainer(cfg)
tr.train()
w = torch.cat([p.detach().flatten() for p in tr.model.parameters()])
other = [torch.zeros_like(w) for _ in range(tr.world)]
dist.all_gather(other, w)
assert tr.world == 2 and all(torch.equal(w, o) for o in other), "ranks diverged"
assert torch.isfinite(w).all()
if tr.rank == 0:
    print("DDP_OK", tr.step)
dist.destroy_process_group()
