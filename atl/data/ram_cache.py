"""RAM-resident event-window cache and a threaded prefetching batch loader (speed only, data is identical).

Why: on DSEC a training batch is ~14M events.  The streaming ``DataLoader`` path re-reads the h5 file, rectifies,
stable-sorts and pickles those events between processes on *every* step, which starves the GPU (it idles 40-50% of
the time).  Here every window is processed once, with exactly the code the streaming path uses
(``EventPacket.from_arrays``), written to a RAM-backed directory (``/dev/shm``, no disk is used), and a background
thread assembles the next batch in pinned memory and copies it to the GPU while the current step trains.

Only useful when the whole training subset fits in RAM (proxy runs: 400 windows ~= 10.5 GB).  The full DSEC set
(24.5k windows ~= 650 GB) does not fit, the trainer then keeps the streaming loader.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import threading
import warnings
from pathlib import Path

import numpy as np
import torch

from ..core.events import EventPacket

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
_FORMAT = 1
_G: dict = {}


def _unwrap(ds):
    """(base dataset, list of indices into it) for a ``Subset`` or a plain dataset."""
    if isinstance(ds, torch.utils.data.Subset):
        return ds.dataset, [int(i) for i in ds.indices]
    return ds, list(range(len(ds)))


def _key(base, idx, H, W) -> str:
    seqs = [(s.name, len(s), s.windows) for s in getattr(base, "seqs", [])]
    return hashlib.sha1(json.dumps([_FORMAT, seqs, idx, H, W]).encode()).hexdigest()[:16]


def _init_worker():
    torch.set_num_threads(1)          # avoid OpenMP oversubscription / fork deadlocks in the children


def _work(args):
    """Process one window with the SAME code path as ``collate`` and write it to ``out``."""
    j, i, out = args
    it = _G["ds"][i]
    H, W = _G["HW"]
    pk = EventPacket.from_arrays(it["x"], it["y"], it["t"], it["p"], H, W, duration=it["duration"],
                                 normalize_time=False)
    np.save(f"{out}/{j}_xy.npy", pk.xy.numpy())
    np.save(f"{out}/{j}_t.npy", pk.t.numpy())
    np.save(f"{out}/{j}_p.npy", (pk.p > 0).to(torch.int8).numpy())
    return j, int(pk.n), float(it["duration"]), str(it["seq"]), int(it["file_index"])


def build_ram_cache(ds, H: int, W: int, root: str = "/dev/shm/atl_cache", nproc: int | None = None,
                    est_mb_per_window: float = 32.0) -> Path:
    """Process every window of ``ds`` once and return the cache directory (re-used if it already exists)."""
    base, idx = _unwrap(ds)
    root = Path(root)
    out = root / _key(base, idx, H, W)
    if (out / "meta.json").exists():
        return out
    root.mkdir(parents=True, exist_ok=True)
    need = len(idx) * est_mb_per_window * 2 ** 20
    free = shutil.disk_usage(root).free
    if free < need * 1.1 + 2 * 2 ** 30:
        raise RuntimeError(f"RAM cache needs ~{need / 2 ** 30:.1f} GB but only {free / 2 ** 30:.1f} GB free in {root}")
    tmp = Path(f"{out}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    _G["ds"], _G["HW"] = base, (H, W)
    try:
        with mp.get_context("fork").Pool(nproc or min(16, os.cpu_count() or 4), initializer=_init_worker) as pool:
            res = pool.map(_work, [(j, i, str(tmp)) for j, i in enumerate(idx)], chunksize=1)
        res.sort()
        json.dump({"n_events": [r[1] for r in res], "duration": [r[2] for r in res], "seq": [r[3] for r in res],
                   "file_index": [r[4] for r in res]}, open(tmp / "meta.json", "w"))
        os.rename(tmp, out)           # atomic publish: a half-built cache is never picked up
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        _G.clear()
    return out


class RamBatchLoader:
    """Iterates shuffled batches of cached windows; assembly + host-to-device copy run in a background thread.

    Mimics what ``Trainer`` needs from a ``DataLoader``: ``len()``, iteration yielding
    ``{"events": EventPacket (already on device), "seqs", "file_index"}`` and a ``sampler`` attribute.
    """
    sampler = None

    def __init__(self, root, batch_size: int, H: int, W: int, device, seed: int = 0, depth: int = 3):
        self.root = Path(root)
        m = json.load(open(self.root / "meta.json"))
        self.n_ev, self.dur, self.seq, self.fidx = m["n_events"], m["duration"], m["seq"], m["file_index"]
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.bs, self.H, self.W, self.dev = batch_size, H, W, dev
        self.seed, self.depth, self._epoch = seed, depth, 0
        self._cuda = self.dev.type == "cuda"
        self._cap, self._buf = 0, None
        self._stream = torch.cuda.Stream(self.dev) if self._cuda else None

    def __len__(self) -> int:
        return len(self.n_ev) // self.bs                      # drop_last, like the streaming loader

    def _ensure(self, N: int):
        """Reusable (pinned) staging buffers with room for ``N`` events."""
        if N > self._cap:
            cap = int(N * 1.25)
            pin = self._cuda
            self._buf = (torch.empty((cap, 2), dtype=torch.float32, pin_memory=pin),
                         torch.empty(cap, dtype=torch.float32, pin_memory=pin),
                         torch.empty(cap, dtype=torch.int8, pin_memory=pin))
            self._cap = cap
        return self._buf

    def _load(self, ids) -> dict:
        n = [self.n_ev[i] for i in ids]
        N = sum(n)
        xy, t, p = self._ensure(N)
        o = 0
        for i, k in zip(ids, n):                              # page-cache (RAM) -> staging buffer
            xy[o:o + k].copy_(torch.from_numpy(np.load(self.root / f"{i}_xy.npy", mmap_mode="r")))
            t[o:o + k].copy_(torch.from_numpy(np.load(self.root / f"{i}_t.npy", mmap_mode="r")))
            p[o:o + k].copy_(torch.from_numpy(np.load(self.root / f"{i}_p.npy", mmap_mode="r")))
            o += k
        dur = torch.tensor([self.dur[i] for i in ids], dtype=torch.float32)
        counts = torch.tensor(n)
        B = len(ids)

        def _to_dev(dev, nb):
            xy_g, t_g = xy[:N].to(dev, non_blocking=nb), t[:N].to(dev, non_blocking=nb)
            p_g = p[:N].to(dev, non_blocking=nb).to(torch.float32) * 2.0 - 1.0     # int8 {0,1} -> {-1,+1}
            b_g = torch.repeat_interleave(torch.arange(B, device=dev), counts.to(dev))
            return EventPacket(xy_g, t_g, p_g, b_g, B, self.H, self.W, dur.to(dev))

        if self._cuda:
            with torch.cuda.stream(self._stream):
                ev = _to_dev(self.dev, True)
            self._stream.synchronize()                        # copies done -> staging buffer reusable
        else:
            ev = _to_dev(self.dev, False)
            ev = EventPacket(ev.xy.clone(), ev.t.clone(), ev.p.clone(), ev.b, ev.batch_size, ev.height, ev.width,
                             ev.duration)                     # staging buffer is reused: do not alias it
        return {"events": ev, "seqs": [self.seq[i] for i in ids], "file_index": [self.fidx[i] for i in ids]}

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + self._epoch)
        self._epoch += 1
        order = torch.randperm(len(self.n_ev), generator=g).tolist()
        batches = [order[k * self.bs:(k + 1) * self.bs] for k in range(len(self))]
        q: queue.Queue = queue.Queue(maxsize=self.depth)
        stop = threading.Event()

        def put(x):
            while not stop.is_set():
                try:
                    q.put(x, timeout=0.2)
                    return
                except queue.Full:
                    pass

        def produce():
            try:
                if self._cuda:
                    torch.cuda.set_device(self.dev)
                for ids in batches:
                    if stop.is_set():
                        return
                    put(self._load(ids))
                put(None)
            except BaseException as e:                        # surface producer errors in the training loop
                put(e)

        threading.Thread(target=produce, daemon=True).start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                if self._cuda:                                # tensors were allocated on the copy stream
                    cur = torch.cuda.current_stream(self.dev)
                    e = item["events"]
                    for x in (e.xy, e.t, e.p, e.b, e.duration):
                        x.record_stream(cur)
                yield item
        finally:
            stop.set()
