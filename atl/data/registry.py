"""Dataset registry: the trainer asks for a dataset by name, so adding one does not touch the trainer.

A factory takes the :class:`~atl.train.trainer.TrainConfig` and returns ``(train, val, (H, W))``.  Items follow the
contract in :mod:`atl.data.dsec` (``x, y, t in [0, 1], p, duration, seq, file_index`` and, for validation,
``flow (2, H, W)`` with ``valid (H, W)``).

Add one either with ``@register("name")`` or, without editing this package, with ``dataset: "my_module:factory"``.
"""
from __future__ import annotations

import importlib
from typing import Callable, Optional

import torch

_REGISTRY: dict[str, Callable] = {}


def register(name: str):
    """Decorator: register a dataset factory under ``name``."""
    def add(fn):
        _REGISTRY[name] = fn
        return fn
    return add


def available() -> list[str]:
    """Names of the registered datasets."""
    return sorted(_REGISTRY)


def strided(ds, n: Optional[int]):
    """Evenly strided subset of ``n`` items (deterministic), or ``ds`` itself if ``n`` is None / large enough."""
    if n is None or n >= len(ds):
        return ds
    step = len(ds) / float(n)
    return torch.utils.data.Subset(ds, [int(i * step) for i in range(n)])


def build_datasets(cfg):
    """``(train, val, (H, W))`` for ``cfg.dataset``."""
    name = cfg.dataset
    if ":" in name:
        module, fn = name.split(":", 1)
        factory = getattr(importlib.import_module(module), fn)
    elif name in _REGISTRY:
        factory = _REGISTRY[name]
    else:
        raise ValueError(f"unknown dataset {name!r}; registered: {available()} (or use 'module:factory')")
    train, val, hw = factory(cfg)
    return strided(train, cfg.max_train_windows), strided(val, cfg.max_val_windows), hw


@register("dsec")
def _dsec(cfg):
    from .dsec import TRAIN_SEQS, VAL_SEQS, DSECFlowDataset
    train = DSECFlowDataset(cfg.data_root, cfg.train_seqs or TRAIN_SEQS, windows=cfg.train_windows, max_events=None)
    val = DSECFlowDataset(cfg.val_root or cfg.data_root, cfg.val_seqs or VAL_SEQS, windows="gt")
    return train, val, (480, 640)


@register("synthetic")
def _synthetic(cfg):
    from .synthetic_dataset import SyntheticFlowDataset
    train = SyntheticFlowDataset(n=64, seed=0)
    return train, SyntheticFlowDataset(n=8, seed=1000), (train.H, train.W)
