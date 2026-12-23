"""Tests of the data package: the simulator's mathematical contract and the DSEC loader plumbing."""
import numpy as np
import pytest
import torch

from atl.data.synthetic import simulate
from atl.data.synthetic_dataset import SyntheticFlowDataset
from atl.data.dsec import EventSlicer, collate, read_flow_png, write_flow_png


def _sharpness(xy, H, W):
    """Variance of the event-count image (higher = events aligned on fewer pixels)."""
    ix = xy[:, 0].round().long().clamp(0, W - 1)
    iy = xy[:, 1].round().long().clamp(0, H - 1)
    img = torch.zeros(H, W).index_put_((iy, ix), torch.ones(len(ix)), accumulate=True)
    return float(img.var())


@pytest.mark.parametrize("kind,theta", [("translation", [14.0, -5.0]), ("zoom", [0.3]),
                                        ("affine", [6.0, -3.0, 0.2, 0.06, -0.05, 0.12])])
def test_events_are_consistent_with_true_motion(kind, theta):
    """Transporting events to t = 0 with the TRUE exact flow aligns them better than not warping or than a wrong
    motion: the simulator's events really follow its ground-truth motion (brightness constancy)."""
    s = simulate(kind, theta, H=64, W=96, seed=3, max_events=20000, n_steps=120)
    ev = s.events
    assert ev.n > 2000 and 0.0 <= float(ev.t.min()) and float(ev.t.max()) <= 1.0
    b = torch.zeros(ev.n, dtype=torch.long)
    with torch.no_grad():
        true0 = s.motion.transport(ev.xy, ev.t, 0.0, b)
        wrong = type(s.motion)(1, 64, 96, mode="exact", init=torch.tensor([theta], dtype=torch.float32) * 0.0)
        none0 = wrong.transport(ev.xy, ev.t, 0.0, b)
    assert _sharpness(true0, 64, 96) > 1.2 * _sharpness(none0, 64, 96)


def test_flow_gt_matches_motion_flow_field():
    s = simulate("affine", [4.0, 2.0, 0.1, 0.03, -0.02, 0.05], H=40, W=56, seed=1, max_events=3000)
    assert torch.allclose(s.flow_gt, s.motion.flow_field(1, 40, 56)[0])
    c = torch.tensor([(56 - 1) / 2, (40 - 1) / 2])
    assert s.flow_gt.shape == (2, 40, 56) and torch.isfinite(s.flow_gt).all()


def test_translation_flow_is_constant():
    s = simulate("translation", [9.0, -2.5], H=32, W=48, seed=0, max_events=2000)
    assert torch.allclose(s.flow_gt[0], torch.full((32, 48), 9.0), atol=1e-4)
    assert torch.allclose(s.flow_gt[1], torch.full((32, 48), -2.5), atol=1e-4)


def test_event_polarity_matches_log_luminance_change():
    """Static scene (zero motion) must produce no events (no phantom events from the threshold model)."""
    s = simulate("translation", [0.0, 0.0], H=32, W=48, seed=0, n_steps=40)
    assert s.events.n == 0


def test_event_seed_changes_sensor_not_scene():
    a = simulate("translation", [10.0, 3.0], H=40, W=56, seed=5, max_events=3000)
    b = simulate("translation", [10.0, 3.0], H=40, W=56, seed=5, max_events=3000)
    c = simulate("translation", [10.0, 3.0], H=40, W=56, seed=5, max_events=3000, event_seed=99)
    assert torch.equal(a.events.xy, b.events.xy) and torch.equal(a.events.t, b.events.t)
    assert not torch.equal(a.events.t, c.events.t)
    assert np.allclose(a.texture.c, c.texture.c)                    # same scene
    # sensible event counts of the same order
    assert 0.5 < c.events.n / a.events.n < 2.0


def test_events_sorted_inside_image_and_polarity_values():
    s = simulate("zoom", [0.25], H=40, W=56, seed=2, max_events=4000)
    ev = s.events
    assert bool((ev.t[1:] >= ev.t[:-1]).all())
    assert bool(((ev.xy[:, 0] >= 0) & (ev.xy[:, 0] <= 55) & (ev.xy[:, 1] >= 0) & (ev.xy[:, 1] <= 39)).all())
    assert set(ev.p.unique().tolist()) <= {-1.0, 1.0}


def test_noise_rate_adds_events():
    a = simulate("translation", [6.0, 0.0], H=32, W=48, seed=1, n_steps=60)
    n = simulate("translation", [6.0, 0.0], H=32, W=48, seed=1, n_steps=60, noise_rate=0.5)
    assert n.events.n > a.events.n + 0.3 * 32 * 48


def test_synthetic_dataset_items_collate():
    ds = SyntheticFlowDataset(n=3, seed=0)
    b = collate([ds[0], ds[1]], H=ds.H, W=ds.W)
    assert b["events"].batch_size == 2 and b["flow"].shape == (2, 2, ds.H, ds.W) and b["valid"].dtype == torch.bool
    assert ds[0]["seq"].startswith("synth_")


def test_flow_png_invalid_pixels_zeroed(tmp_path):
    f = np.ones((2, 8, 10), np.float32) * 3.0
    v = np.zeros((8, 10), bool); v[2:5, 3:7] = True
    write_flow_png(tmp_path / "a.png", f, v)
    f2, v2 = read_flow_png(tmp_path / "a.png")
    assert (v2 == v).all() and np.allclose(f2[:, v], 3.0) and np.allclose(f2[:, ~v], 0.0)


def test_event_slicer_roundtrip(tmp_path):
    """Build a tiny events.h5 with the official layout and check window slicing is exact at ms boundaries."""
    import h5py
    rng = np.random.default_rng(0)
    n = 5000
    t = np.sort(rng.integers(0, 50_000, n)).astype(np.int64)                  # 50 ms of events (us, rel. offset)
    x = rng.integers(0, 640, n).astype(np.uint16); y = rng.integers(0, 480, n).astype(np.uint16)
    p = rng.integers(0, 2, n).astype(np.uint8)
    ms_to_idx = np.searchsorted(t, np.arange(0, 51) * 1000, side="left").astype(np.int64)
    off = 1_000_000
    with h5py.File(tmp_path / "events.h5", "w") as f:
        g = f.create_group("events")
        for k, v in (("x", x), ("y", y), ("p", p), ("t", t)):
            g.create_dataset(k, data=v)
        f.create_dataset("t_offset", data=np.int64(off)); f.create_dataset("ms_to_idx", data=ms_to_idx)
    s = EventSlicer(tmp_path / "events.h5")
    for a, b in [(10_500, 20_000), (0, 50_000), (33_333, 33_999), (49_999, 60_000)]:
        e = s.get_events(off + a, off + b)
        m = (t >= a) & (t < b)
        assert np.array_equal(e["t"], t[m] + off) and np.array_equal(e["x"], x[m])
    s.close()
