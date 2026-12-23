"""DSEC loaders: event slicing, rectification, flow ground truth, benchmark PNG format.

Official layout (``<root>/<sequence>/``)::

    <seq>_events_left/events.h5          datasets events/{x,y,t,p}, t_offset, ms_to_idx
    <seq>_events_left/rectify_map.h5     rectify_map (480, 640, 2): raw (y, x) -> rectified (x, y)
    <seq>_optical_flow_forward_event/*.png   16-bit PNG, BGR = (valid, y*128+2^15, x*128+2^15)
    <seq>_optical_flow_forward_timestamps.txt  rows "from_us, to_us" (one per PNG, in sorted file order)
    <seq>_image_timestamps.txt           one timestamp (us) per image
    test: a CSV per sequence (``<test_csv_dir>/<seq>.csv``): from_us, to_us, file_index

Item contract (all loaders): dict with ``x, y`` (rectified pixels, float32), ``t`` in [0, 1] normalised inside
the window, ``p`` in {-1, +1}, ``duration`` (s), ``seq``, ``file_index``; plus ``flow`` (2, H, W) float32 in
(x, y) order and ``valid`` (H, W) bool when ground truth exists.

Window modes
------------
``gt``       the flow-ground-truth intervals (validation).
``test``     the benchmark's test intervals (needs ``test_csv_dir``).
``images``   self-supervised training: [ts_i, ts_{i+2}] for even i (two image periods = one 100 ms flow interval).
``sliding``  fixed ``window_us`` windows every ``stride_us`` over the whole recording.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..core.events import EventPacket

H_DSEC, W_DSEC = 480, 640

# MotionPriorCMax / DSEC splits.  VAL follows docs/ATTACK_SURFACE.md.  TRAIN defaults to every DSEC train
# sequence except VAL (override via the ``seqs`` argument): the exact list the paper used was not recoverable.
VAL_SEQS = ["zurich_city_05_b", "zurich_city_11_c"]
TRAIN_SEQS = ["interlaken_00_c", "interlaken_00_d", "interlaken_00_e", "interlaken_00_f", "interlaken_00_g",
              "thun_00_a", "zurich_city_00_a", "zurich_city_00_b", "zurich_city_01_a", "zurich_city_01_b",
              "zurich_city_01_c", "zurich_city_01_d", "zurich_city_01_e", "zurich_city_01_f", "zurich_city_02_a",
              "zurich_city_02_b", "zurich_city_02_c", "zurich_city_02_d", "zurich_city_02_e", "zurich_city_03_a",
              "zurich_city_04_a", "zurich_city_04_b", "zurich_city_04_c", "zurich_city_04_d", "zurich_city_04_e",
              "zurich_city_04_f", "zurich_city_05_a", "zurich_city_06_a", "zurich_city_07_a", "zurich_city_08_a",
              "zurich_city_09_a", "zurich_city_09_b", "zurich_city_09_c", "zurich_city_09_d", "zurich_city_09_e",
              "zurich_city_10_a", "zurich_city_10_b", "zurich_city_11_a", "zurich_city_11_b"]
TEST_SEQS = ["interlaken_00_b", "interlaken_01_a", "thun_01_a", "thun_01_b", "zurich_city_12_a",
             "zurich_city_14_c", "zurich_city_15_a"]


# ------------------------------------------------------------------------------------------------ PNG format
def read_flow_png(path):
    """Read a DSEC flow PNG -> (flow (2, H, W) float32 in (x, y) order, valid (H, W) bool)."""
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.dtype != np.uint16:
        raise IOError(f"not a 16-bit 3-channel flow PNG: {path}")
    b, g, r = im[..., 0], im[..., 1], im[..., 2]
    flow = np.stack([(r.astype(np.float32) - 2 ** 15) / 128.0, (g.astype(np.float32) - 2 ** 15) / 128.0])
    valid = b > 0
    flow[:, ~valid] = 0.0
    return flow, valid


def write_flow_png(path, flow, valid=None):
    """Write flow (2, H, W) in (x, y) order as a DSEC 16-bit PNG (R = x*128 + 2^15, G = y*128 + 2^15, B = valid)."""
    import cv2
    flow = np.asarray(flow, dtype=np.float32)
    _, h, w = flow.shape
    valid = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool)
    im = np.zeros((h, w, 3), np.uint16)
    im[..., 2] = np.clip(np.round(flow[0] * 128.0) + 2 ** 15, 0, 65535).astype(np.uint16)
    im[..., 1] = np.clip(np.round(flow[1] * 128.0) + 2 ** 15, 0, 65535).astype(np.uint16)
    im[..., 0] = valid.astype(np.uint16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), im):
        raise IOError(f"could not write {path}")


# ------------------------------------------------------------------------------------------------ events
class EventSlicer:
    """Fast time-window access to a DSEC ``events.h5`` using its millisecond index."""

    def __init__(self, h5_path):
        import h5py
        import hdf5plugin  # noqa: F401  (registers the blosc filter)
        self.f = h5py.File(str(h5_path), "r")
        self.ev = self.f["events"]
        self.t_offset = int(self.f["t_offset"][()])
        self.ms_to_idx = np.asarray(self.f["ms_to_idx"], dtype=np.int64)
        self.n = self.ev["t"].shape[0]
        self.t_first = int(self.ev["t"][0]) + self.t_offset
        self.t_last = int(self.ev["t"][-1]) + self.t_offset

    def _idx(self, ms: int, side: str, t_rel_us: int) -> int:
        """Index of the first event with t >= ms*1000, via the table when inside it, else by search."""
        if 0 <= ms < len(self.ms_to_idx):
            return int(self.ms_to_idx[ms])
        return 0 if ms < 0 else self.n

    def get_events(self, t0_us: int, t1_us: int):
        """Events with t0 <= t < t1 (absolute microseconds) as a dict of numpy arrays x, y, p, t (t absolute)."""
        r0, r1 = int(t0_us) - self.t_offset, int(t1_us) - self.t_offset
        i0 = self._idx(math.floor(r0 / 1000), "lo", r0)
        i1 = self._idx(math.ceil(r1 / 1000), "hi", r1)
        t = np.asarray(self.ev["t"][i0:i1], dtype=np.int64)
        m = (t >= r0) & (t < r1)
        return {"x": np.asarray(self.ev["x"][i0:i1])[m], "y": np.asarray(self.ev["y"][i0:i1])[m],
                "p": np.asarray(self.ev["p"][i0:i1])[m], "t": t[m] + self.t_offset}

    def close(self):
        """Close the file."""
        self.f.close()


def _read_rows(path, ncols: int) -> np.ndarray:
    """Numeric rows of a small CSV / txt file, skipping comment or header lines."""
    rows = []
    for line in open(path):
        parts = [s.strip() for s in line.replace(",", " ").split()]
        if len(parts) >= ncols:
            try:
                rows.append([int(float(s)) for s in parts[:ncols]])
            except ValueError:
                continue
    return np.asarray(rows, dtype=np.int64).reshape(-1, ncols)


class DSECSequence:
    """One DSEC sequence (see module doc for layouts and window modes)."""

    def __init__(self, seq_dir, windows: str = "gt", test_csv: Optional[str] = None, max_events: Optional[int] = None,
                 window_us: int = 100_000, stride_us: int = 50_000, seed: int = 0):
        self.dir = Path(seq_dir)
        self.name = self.dir.name
        self.windows, self.max_events, self.seed = windows, max_events, seed
        ev_dir = self._first_existing([self.dir / f"{self.name}_events_left", self.dir / "events_left"])
        self.h5_path, self.rmap_path = ev_dir / "events.h5", ev_dir / "rectify_map.h5"
        self._slicer = None
        self._rmap = None
        self.flow_files: List[Path] = []
        self.file_index: List[int] = []
        if windows == "gt":
            fdir = self._first_existing([self.dir / f"{self.name}_optical_flow_forward_event",
                                         self.dir / "flow" / "forward"])
            self.flow_files = sorted(fdir.glob("*.png"))
            ts = _read_rows(self._first_existing([self.dir / f"{self.name}_optical_flow_forward_timestamps.txt",
                                                  self.dir / "flow" / "forward_timestamps.txt"]), 2)
            if len(ts) != len(self.flow_files):
                raise ValueError(f"{self.name}: {len(self.flow_files)} flow PNGs but {len(ts)} timestamp rows")
            self.win = ts
            self.file_index = [int(p.stem) for p in self.flow_files]
        elif windows == "test":
            if test_csv is None:
                raise ValueError("windows='test' needs test_csv (file or directory of <seq>.csv)")
            p = Path(test_csv)
            p = p / f"{self.name}.csv" if p.is_dir() else p
            rows = _read_rows(p, 3)
            self.win, self.file_index = rows[:, :2], [int(i) for i in rows[:, 2]]
        elif windows == "images":
            ts = _read_rows(self._first_existing([self.dir / f"{self.name}_image_timestamps.txt",
                                                  self.dir / "images" / "timestamps.txt"]), 1)[:, 0]
            starts = np.arange(0, len(ts) - 2, 2)
            self.win = np.stack([ts[starts], ts[starts + 2]], 1)
            self.file_index = list(range(len(self.win)))
        elif windows == "sliding":
            s = self.slicer
            starts = np.arange(s.t_first, s.t_last - window_us, stride_us, dtype=np.int64)
            self.win = np.stack([starts, starts + window_us], 1)
            self.file_index = list(range(len(self.win)))
        else:
            raise ValueError(f"unknown windows mode {windows!r}")

    @staticmethod
    def _first_existing(cands):
        for c in cands:
            if Path(c).exists():
                return Path(c)
        raise FileNotFoundError(f"none of {[str(c) for c in cands]}")

    @property
    def slicer(self) -> EventSlicer:
        """Lazily opened slicer (h5 handles cannot be pickled into DataLoader workers)."""
        if self._slicer is None:
            self._slicer = EventSlicer(self.h5_path)
        return self._slicer

    @property
    def rectify_map(self) -> np.ndarray:
        """(H, W, 2) map from raw pixel (y, x) to rectified (x, y)."""
        if self._rmap is None:
            import h5py
            with h5py.File(str(self.rmap_path), "r") as f:
                self._rmap = np.asarray(f["rectify_map"], dtype=np.float32)
        return self._rmap

    def __len__(self) -> int:
        return len(self.win)

    def __getitem__(self, i: int) -> dict:
        t0, t1 = int(self.win[i, 0]), int(self.win[i, 1])
        e = self.slicer.get_events(t0, t1)
        xy = self.rectify_map[e["y"].astype(np.int64), e["x"].astype(np.int64)]             # (N, 2) rectified
        keep = (xy[:, 0] > -0.5) & (xy[:, 0] < W_DSEC - 0.5) & (xy[:, 1] > -0.5) & (xy[:, 1] < H_DSEC - 0.5)
        x, y = xy[keep, 0], xy[keep, 1]
        t = ((e["t"][keep] - t0) / float(t1 - t0)).astype(np.float32)
        p = (2.0 * e["p"][keep].astype(np.float32) - 1.0)
        if self.max_events is not None and t.size > self.max_events:
            rng = np.random.default_rng([self.seed, i])
            k = np.sort(rng.choice(t.size, self.max_events, replace=False))
            x, y, t, p = x[k], y[k], t[k], p[k]
        item = {"x": x.astype(np.float32), "y": y.astype(np.float32), "t": t, "p": p,
                "duration": (t1 - t0) * 1e-6, "seq": self.name, "file_index": self.file_index[i]}
        if self.windows == "gt":
            flow, valid = read_flow_png(self.flow_files[i])
            item["flow"], item["valid"] = flow, valid
        return item


class DSECFlowDataset(torch.utils.data.Dataset):
    """Concatenation of :class:`DSECSequence` over ``seqs`` found under ``root`` (missing sequences are skipped
    with a warning so a partial download still trains)."""

    def __init__(self, root, seqs: Sequence[str], windows: str = "gt", max_events: Optional[int] = None,
                 test_csv_dir: Optional[str] = None, **kw):
        self.seqs: List[DSECSequence] = []
        for s in seqs:
            d = Path(root) / s
            if not d.exists() or (windows != "test" and not (d / ".done").exists() and not _has_events(d, s)):
                print(f"[DSECFlowDataset] skipping {s}: not found under {root}")
                continue
            self.seqs.append(DSECSequence(d, windows=windows, test_csv=test_csv_dir, max_events=max_events, **kw))
        if not self.seqs:
            raise FileNotFoundError(f"no sequences from {list(seqs)[:3]}... under {root}")
        self.cum = np.cumsum([0] + [len(s) for s in self.seqs])

    def __len__(self) -> int:
        return int(self.cum[-1])

    def __getitem__(self, i: int) -> dict:
        k = int(np.searchsorted(self.cum, i, side="right") - 1)
        return self.seqs[k][i - int(self.cum[k])]


def _has_events(d: Path, s: str) -> bool:
    return (d / f"{s}_events_left" / "events.h5").exists()


def collate(items: List[dict], H: int = H_DSEC, W: int = W_DSEC) -> dict:
    """Batch items into ``events`` (packed :class:`EventPacket`), ``flow`` (B,2,H,W), ``valid`` (B,H,W), ``seqs``,
    ``file_index``."""
    pk = [EventPacket.from_arrays(it["x"], it["y"], it["t"], it["p"], H, W, duration=it["duration"],
                                  normalize_time=False) for it in items]
    out = {"events": EventPacket.collate(pk), "seqs": [it["seq"] for it in items],
           "file_index": [it["file_index"] for it in items]}
    if "flow" in items[0]:
        out["flow"] = torch.from_numpy(np.stack([it["flow"] for it in items])).float()
        out["valid"] = torch.from_numpy(np.stack([it["valid"] for it in items]))
    return out
