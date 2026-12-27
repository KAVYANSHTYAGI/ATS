"""Self-supervised training of dense continuous-time motion with a pluggable alignment loss.

The *only* difference between the baseline run (MotionPriorCMax loss) and ours is ``loss.name`` in the config;
network (U-Net, 15 voxel bins), trajectory prior (degree-1 polynomial on DSEC), data, optimiser and schedule are
shared; the method-specific settings (learning rate, clipping, bandwidth schedule) are listed in README.md.  Launch single-GPU with ``python scripts/train.py --config ...`` or multi-GPU with
``torchrun --nproc_per_node=2 scripts/train.py --config ...``.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

from ..data.registry import build_datasets
from ..eval.flow_metrics import Accumulator, flow_errors
from ..models.unet import UNet
from ..motion import PixelTrajectories
from ..objectives import Regularized, build as build_objective
from ..objectives.photometric import photometric_error
from ..ops import voxel_grid


@dataclass
class TrainConfig:
    """All training settings (YAML-loadable); the loss is a dict passed to ``atl.objectives.build``."""
    # data
    dataset: str = "dsec"                 # "dsec" | "synthetic"
    data_root: str = "data/dsec/train"
    train_windows: str = "images"         # dsec: "images" (MotionPriorCMax) | "gt" | "sliding"
    val_root: Optional[str] = None        # defaults to data_root
    train_seqs: Optional[list] = None     # dsec: sequence names (default: atl.data.dsec.TRAIN_SEQS)
    val_seqs: Optional[list] = None       # dsec: sequence names (default: atl.data.dsec.VAL_SEQS)
    max_train_windows: Optional[int] = None  # proxy runs: keep an evenly strided subset of this many windows
    max_val_windows: Optional[int] = None    # proxy runs: same for validation
    max_events: Optional[int] = None      # per sample for the LOSS (network input always uses all events)
    num_workers: int = 8
    # model
    num_bins: int = 15
    K: int = 1
    basis: str = "polynomial"
    base_channels: int = 64
    init_mode: str = "fan_in"             # "fan_out": official MotionPriorCMax weight initialisation
    # joint intensity prediction (Guo et al. 2025): extra output channel + photometric error; 0 = off
    phe_weight: float = 0.0
    phe_C: float = 0.2
    intensity_tv: float = 0.001
    flow_pool: int = 0                    # average-pool the flow output by this and upsample again (Guo et al.: 16)
    flow_tv: float = 0.0                  # weight of mean |grad flow| on the full-resolution output (Guo et al.: 10)
    # loss
    loss: dict = field(default_factory=lambda: {"name": "mpcm"})
    # optimisation (MotionPriorCMax DSEC: Adam, lr 1e-4, total batch 14 on 2 GPUs, 100 epochs in the public config)
    batch_size: int = 7                   # per GPU
    lr: float = 1e-4
    epochs: int = 100
    grad_clip: float = 10.0
    weight_decay: float = 0.0
    optimizer: str = "adam"             # "adam" (default, unchanged) | "adamw" (official MotionPriorCMax: AdamW, weight_decay 0.01)
    schedule: str = "constant"            # "constant" | "cosine"
    # bandwidth annealing for anchored losses (start, end, fraction of training)
    anneal: Optional[list] = None
    # lag-window curriculum for anchored losses (start, end, fraction of training), see docs: hypothesis H5
    anneal_tau: Optional[list] = None
    # warm start: load network weights from this checkpoint before training (hypothesis H7)
    init_ckpt: Optional[str] = None
    # speed only (identical data and loss, see atl/data/ram_cache.py): keep the training windows in RAM and prefetch
    # batches in a thread; draw the loss-event subsample on the GPU.  Off by default.
    ram_cache: bool = False
    gpu_subsample: bool = False
    cache_root: str = "/dev/shm/atl_cache"
    resume: bool = False            # continue from out_dir/last.pt (model, optimizer, step, epoch) if it exists
    loss_chunk: int = 0             # >0: evaluate the loss on this many samples at a time (network forward/BN over the whole batch;
                                    # exact: samples are independent and the pooled mean is recombined by event counts)
    accum_steps: int = 1            # micro-batches per optimizer step (2 x batch 7 = official 2-GPU batch 14); 1 = unchanged
    detach_origin: bool = False     # ATS: do not backprop through the fixed-point origin solve (see PixelTrajectories)
    # bookkeeping
    out_dir: str = "runs/default"
    val_every: int = 1
    log_every: int = 50
    seed: int = 0
    max_steps: Optional[int] = None       # smoke tests

    def __post_init__(self):
        # PyYAML reads "5e-05" (no dot) as a string: convert numeric fields so a config cannot fail deep in training
        for name in ("lr", "weight_decay", "grad_clip"):
            setattr(self, name, float(getattr(self, name)))

    @staticmethod
    def from_yaml(path) -> "TrainConfig":
        """Load a :class:`TrainConfig` from a YAML file."""
        import yaml
        d = yaml.safe_load(open(path))
        return TrainConfig(**d)


def _ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))   # one GPU per process
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _collate_fn(cfg, H, W):
    from ..data.dsec import collate as dsec_collate

    def f(items):
        b = dsec_collate(items, H=H, W=W)
        b["H"], b["W"] = H, W
        return b
    return f


class Trainer:
    """Owns model, loss, optimiser, data loaders; runs training, validation and checkpointing."""
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.rank, self.world = _ddp()
        self.dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.seed + self.rank)
        self.train_ds, self.val_ds, (self.H, self.W) = build_datasets(cfg)
        self.model = UNet(cfg.num_bins, 2 * cfg.K + int(cfg.phe_weight > 0), cfg.base_channels, cfg.init_mode,
                          cfg.flow_pool, 2 * cfg.K).to(self.dev)
        if cfg.init_ckpt:
            sd, own = torch.load(cfg.init_ckpt, map_location="cpu")["model"], self.model.state_dict()
            for k in ("outc.weight", "outc.bias"):          # new intensity channel: starts at zero
                if sd[k].shape != own[k].shape:
                    new = torch.zeros_like(own[k]); new[:sd[k].shape[0]] = sd[k]; sd[k] = new
            self.model.load_state_dict(sd)
        if self.world > 1:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.dev.index] if self.dev.type == "cuda" else None)
        self.loss_fn = build_objective(**cfg.loss)
        opt_cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
        self.opt = opt_cls(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sampler = torch.utils.data.distributed.DistributedSampler(self.train_ds) if self.world > 1 else None
        self.train_dl = None
        if cfg.ram_cache and cfg.dataset == "dsec" and self.world == 1:
            try:      # fall back to the streaming loader (never fail a run) if the cache cannot be built
                from ..data.ram_cache import RamBatchLoader, build_ram_cache
                t_c = time.time()
                root = build_ram_cache(self.train_ds, self.H, self.W, cfg.cache_root)
                self.train_dl = RamBatchLoader(root, cfg.batch_size, self.H, self.W, self.dev, seed=cfg.seed)
                print(f"[Trainer] RAM cache ready ({len(self.train_dl.n_ev)} windows, {time.time() - t_c:.0f}s): {root}",
                      flush=True)
            except Exception as e:
                print(f"[Trainer] ram_cache unavailable ({e!r}); using the streaming loader", flush=True)
        if self.train_dl is None:
            self.train_dl = torch.utils.data.DataLoader(
                self.train_ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                num_workers=cfg.num_workers, collate_fn=_collate_fn(cfg, self.H, self.W), drop_last=True,
                persistent_workers=cfg.num_workers > 0)
        self.val_dl = torch.utils.data.DataLoader(self.val_ds, batch_size=1, shuffle=False,
                                                  num_workers=min(cfg.num_workers, 4),
                                                  collate_fn=_collate_fn(cfg, self.H, self.W))
        self.out = Path(cfg.out_dir)
        if self.rank == 0:
            self.out.mkdir(parents=True, exist_ok=True)
            json.dump(asdict(cfg), open(self.out / "config.json", "w"), indent=1)
        self.step = 0
        self.total_steps = cfg.max_steps or cfg.epochs * max(len(self.train_dl) // max(cfg.accum_steps, 1), 1)
        self.best = math.inf

    # ------------------------------------------------------------------------------------------------
    def motion_from_batch(self, batch):
        """Voxelise the batch, run the network, wrap the output as pixel trajectories."""
        ev = batch["events"].to(self.dev)
        vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, ev.batch_size, self.cfg.num_bins, self.H, self.W)
        coeff = self.model(vox)[:, :2 * self.cfg.K]
        return ev, PixelTrajectories(coeff, K=self.cfg.K, basis_kind=self.cfg.basis,
                                          detach_origin=self.cfg.detach_origin)

    def _chunked_step(self, batch, acc_n):
        """Forward the network on the whole batch (BN statistics over all samples), then evaluate the loss
        ``loss_chunk`` samples at a time, backpropagating into a detached copy of the network output so that only one
        chunk's loss graph is alive.  Reproduces the whole-batch loss and gradient: the data term is a mean over
        anchors, so chunks are weighted by their anchor counts (``out["n"]``), and the smoothness term, a mean over
        samples, is evaluated once on the whole batch."""
        cfg = self.cfg
        data_loss, reg = self.loss_fn, None
        if isinstance(data_loss, Regularized):
            if data_loss.reg != "tv":
                raise ValueError("loss_chunk supports only the tv regulariser")
            data_loss, reg = data_loss.base, data_loss
        ev = batch["events"].to(self.dev)
        vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, ev.batch_size, cfg.num_bins, self.H, self.W)
        coeff = self.model(vox)
        leaf = coeff.detach().requires_grad_(True)
        B, total, count = ev.batch_size, 0.0, 0
        for k0 in range(0, B, cfg.loss_chunk):
            k1 = min(B, k0 + cfg.loss_chunk)
            m = (ev.b >= k0) & (ev.b < k1)
            sub = type(ev)(ev.xy[m], ev.t[m], ev.p[m], ev.b[m] - k0, k1 - k0, ev.height, ev.width,
                           None if ev.duration is None else ev.duration[k0:k1], dict(ev.meta))
            if cfg.max_events:
                sub = sub.subsample(cfg.max_events * sub.batch_size, on_device=cfg.gpu_subsample)
            motion = PixelTrajectories(leaf[k0:k1, :2 * cfg.K], K=cfg.K, basis_kind=cfg.basis, detach_origin=cfg.detach_origin)
            o = data_loss(sub, motion)
            if "n" not in o:
                raise ValueError(f"loss_chunk needs a loss that reports its anchor count; {cfg.loss['name']} does not")
            n = int(o["n"])
            if n:                                       # an empty chunk has no mean (it would be NaN)
                (o["loss"] * (n / acc_n)).backward()
                total += float(o["loss"].detach()) * n
                count += n
            del o, motion, sub
        if leaf.grad is None:
            leaf.grad = torch.zeros_like(leaf)
        leaf.grad /= max(count, 1)
        loss = total / max(count, 1)
        score = -loss
        if reg is not None:
            r = reg.penalty(ev, PixelTrajectories(leaf[:, :2 * cfg.K], K=cfg.K, basis_kind=cfg.basis,
                                                  detach_origin=cfg.detach_origin))
            (reg.weight * r / acc_n).backward()
            loss += reg.weight * float(r.detach())
        l, extra = self._extra_losses(ev, leaf, acc_n)
        loss += l
        coeff.backward(leaf.grad)
        return {"loss": torch.tensor(loss), "score": torch.tensor(score), **extra}

    def _extra_losses(self, ev, leaf, acc_n):
        """Photometric error, intensity TV and flow TV; backpropagates into ``leaf`` (a detached network output)."""
        cfg = self.cfg; F = 2 * cfg.K
        grad = lambda a: (a[..., 1:, :] - a[..., :-1, :]).abs().mean() + (a[..., :, 1:] - a[..., :, :-1]).abs().mean()
        value, extra = 0.0, {}
        if cfg.flow_tv > 0:
            tv = cfg.flow_tv * grad(leaf[:, :F]); (tv / acc_n).backward(); value += float(tv.detach())
        if cfg.phe_weight > 0:
            n_all, tot = max(ev.n, 1), 0.0
            for k in range(ev.batch_size):                  # one sample at a time: a small graph, the same sum
                m = ev.b == k
                sub = type(ev)(ev.xy[m], ev.t[m], ev.p[m], ev.b[m] - k, 1, ev.height, ev.width)
                s, _ = photometric_error(sub, PixelTrajectories(leaf[k:k + 1, :F], K=cfg.K, basis_kind=cfg.basis,
                                                                detach_origin=cfg.detach_origin), leaf[k:k + 1, F], cfg.phe_C)
                (cfg.phe_weight * s / n_all / acc_n).backward(); tot += float(s.detach()) / n_all
            tv = cfg.intensity_tv * grad(leaf[:, F]); (tv / acc_n).backward()
            value += cfg.phe_weight * tot + float(tv.detach()); extra["phe"] = torch.tensor(tot)
        return value, extra

    def _lr_at(self):
        if self.cfg.schedule == "cosine":
            return self.cfg.lr * 0.5 * (1 + math.cos(math.pi * min(self.step / self.total_steps, 1.0)))
        return self.cfg.lr

    def _anneal(self):
        a = self.cfg.anneal
        if a and hasattr(self.loss_fn, "set_bandwidth"):
            h0, h1, frac = a
            u = min(1.0, self.step / max(frac * self.total_steps, 1))
            self.loss_fn.set_bandwidth(h0 + (h1 - h0) * u)
        a = self.cfg.anneal_tau
        if a and hasattr(self.loss_fn, "set_tau"):
            t0, t1, frac = a
            u = min(1.0, self.step / max(frac * self.total_steps, 1))
            self.loss_fn.set_tau(t0 + (t1 - t0) * u)

    def train(self):
        """Main loop: optimise, log every ``log_every`` steps, validate and checkpoint every ``val_every`` epochs."""
        cfg = self.cfg
        log = open(self.out / "log.jsonl", "a") if self.rank == 0 else None
        t0 = time.time()
        start_epoch = 0
        if cfg.resume and (self.out / "last.pt").exists():
            ck = torch.load(self.out / "last.pt", map_location="cpu")
            if "opt" in ck:
                m = self.model.module if hasattr(self.model, "module") else self.model
                m.load_state_dict(ck["model"]); self.opt.load_state_dict(ck["opt"])
                self.step, start_epoch, self.best = ck["step"], ck["epoch"], ck.get("best", math.inf)
                print(f"resumed from {self.out/'last.pt'} at step {self.step}, epoch {start_epoch}", flush=True)
        for epoch in range(start_epoch, cfg.epochs):
            self._epoch_done = epoch + 1
            if hasattr(self.train_dl.sampler, "set_epoch"):
                self.train_dl.sampler.set_epoch(epoch)
            self.model.train()
            acc_n = max(cfg.accum_steps, 1)
            micro = 0
            self.opt.zero_grad(set_to_none=True)     # an incomplete trailing group of the last epoch is dropped
            for batch in self.train_dl:
                for g in self.opt.param_groups:
                    g["lr"] = self._lr_at()
                self._anneal()
                if cfg.loss_chunk > 0:
                    out = self._chunked_step(batch, acc_n)
                else:
                    ev = batch["events"].to(self.dev)
                    vox = voxel_grid(ev.xy, ev.t, ev.p, ev.b, ev.batch_size, cfg.num_bins, self.H, self.W)
                    coeff = self.model(vox); leaf = coeff.detach().requires_grad_(True)
                    motion = PixelTrajectories(leaf[:, :2 * cfg.K], K=cfg.K, basis_kind=cfg.basis,
                                               detach_origin=cfg.detach_origin)
                    loss_ev = (ev.subsample(cfg.max_events * ev.batch_size, on_device=cfg.gpu_subsample)
                               if cfg.max_events else ev)
                    out = self.loss_fn(loss_ev, motion)
                    (out["loss"] / acc_n).backward()
                    value, extra = self._extra_losses(ev, leaf, acc_n)      # all events: predecessors must not be dropped
                    out = {**out, "loss": out["loss"].detach() + value, **extra}
                    coeff.backward(leaf.grad)
                micro += 1
                if micro % acc_n:
                    continue                         # accumulate: same as DDP averaging over acc_n workers (BN stays per micro-batch)
                if cfg.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                if log and self.step % cfg.log_every == 0:
                    rec = {"step": self.step, "epoch": epoch, "loss": float(out["loss"].detach()),
                           "lr": self._lr_at(), "sec": time.time() - t0}
                    if torch.cuda.is_available():
                        rec["mem_gb"] = torch.cuda.max_memory_reserved() / 2**30
                    rec.update({k: float(v) for k, v in out.items() if k != "loss" and torch.is_tensor(v) and v.numel() == 1})
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(rec, flush=True)
                if cfg.max_steps and self.step >= cfg.max_steps:
                    break
            if (epoch + 1) % cfg.val_every == 0 or (cfg.max_steps and self.step >= cfg.max_steps):
                res = self.validate()
                if self.rank == 0:
                    rec = {"step": self.step, "epoch": epoch, **{f"val/{k}": v for k, v in res.items()}}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(rec, flush=True)
                    self.save("last.pt")
                    if res.get("EPE", math.inf) < self.best:
                        self.best = res["EPE"]
                        self.save("best.pt")
            if cfg.max_steps and self.step >= cfg.max_steps:
                break
        if log:
            log.close()

    @torch.no_grad()
    def validate(self):
        """Pixel-weighted EPE / AE / NPE on the validation windows that have ground truth."""
        self.model.eval()
        acc = Accumulator()
        for batch in self.val_dl:
            if "flow" not in batch:
                continue
            ev, motion = self.motion_from_batch(batch)
            pred = motion.flow_field(ev.batch_size, self.H, self.W)
            acc.add(flow_errors(pred, batch["flow"].to(self.dev), batch["valid"].to(self.dev)))
        self.model.train()
        return acc.result()

    def save(self, name):
        """Save model weights, step and config to ``out_dir/name``."""
        m = self.model.module if hasattr(self.model, "module") else self.model
        torch.save({"model": m.state_dict(), "opt": self.opt.state_dict(), "step": self.step, "best": self.best,
                    "epoch": getattr(self, "_epoch_done", 0), "config": asdict(self.cfg)}, self.out / (name + ".tmp"))
        os.replace(self.out / (name + ".tmp"), self.out / name)    # atomic: a crash never leaves a half-written file
