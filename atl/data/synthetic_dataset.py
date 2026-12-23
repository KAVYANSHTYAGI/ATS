"""Random synthetic samples in DSEC item format (CPU smoke tests and trainer unit tests).

Each item is a fresh :func:`atl.data.synthetic.simulate` scene (translation / zoom / affine with random
parameters), exposed through the same dict contract as :class:`atl.data.dsec.DSECSequence` so the trainer's
``collate`` and validation work unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from .synthetic import simulate


class SyntheticFlowDataset(torch.utils.data.Dataset):
    """``n`` random scenes of size ``H x W``; item ``i`` is deterministic given ``seed`` (and cached)."""

    def __init__(self, n: int = 64, seed: int = 0, H: int = 48, W: int = 64, max_events: int = 4000,
                 n_steps: int = 60, n_shapes: int = 15):
        self.n, self.seed, self.H, self.W = n, seed, H, W
        self.max_events, self.n_steps, self.n_shapes = max_events, n_steps, n_shapes
        self._cache = {}

    def __len__(self) -> int:
        return self.n

    def _params(self, i: int):
        rng = np.random.default_rng([self.seed, i, 7])
        kind = ["translation", "zoom", "affine"][i % 3]
        s = 0.25 * self.W
        if kind == "translation":
            th = rng.uniform(-s, s, 2)
        elif kind == "zoom":
            th = [rng.uniform(-0.25, 0.25)]
        else:
            th = np.concatenate([rng.uniform(-s / 2, s / 2, 2), rng.uniform(-0.15, 0.15, 4)])
        return kind, np.asarray(th, dtype=np.float64)

    def __getitem__(self, i: int) -> dict:
        if i in self._cache:
            return self._cache[i]
        kind, th = self._params(i)
        s = simulate(kind, th, H=self.H, W=self.W, n_steps=self.n_steps, seed=self.seed * 100003 + i,
                     max_events=self.max_events, n_shapes=self.n_shapes)
        ev = s.events
        item = {"x": ev.xy[:, 0].numpy().astype(np.float32), "y": ev.xy[:, 1].numpy().astype(np.float32),
                "t": ev.t.numpy().astype(np.float32), "p": ev.p.numpy().astype(np.float32),
                "duration": float(ev.duration[0]), "seq": f"synth_{kind}", "file_index": i,
                "flow": s.flow_gt.numpy().astype(np.float32), "valid": np.ones((self.H, self.W), bool)}
        self._cache[i] = item
        return item
