"""Options added for the proxy-experiment loop: defaults must be no-ops, new knobs must act."""
import torch

from atl.data.synthetic import simulate
from atl.motion import Translation
from atl.objectives import AnchoredExact, Regularized, build


def _scene():
    s = simulate("translation", [10.0, -3.0], H=40, W=56, seed=4, n_steps=60, max_events=3000, n_shapes=12)
    m = Translation(1, 40, 56, mode="linear", init=torch.tensor([[10.0, -3.0]]))
    return s.events, m


def test_defaults_unchanged_single_draw():
    ev, m = _scene()
    a = AnchoredExact(n_anchors=None, seed=0)
    b = AnchoredExact(n_anchors=None, seed=0, n_draws=1)
    assert torch.allclose(a(ev, m)["loss"], b(ev, m)["loss"])


def test_n_draws_averages_independent_draws():
    ev, m = _scene()
    one = AnchoredExact(n_anchors=1500, seed=0, n_draws=1)
    four = AnchoredExact(n_anchors=1500, seed=0, n_draws=4)
    v1 = torch.stack([AnchoredExact(n_anchors=1500, seed=k)(ev, m)["loss"] for k in range(8)]).std()
    v4 = torch.stack([AnchoredExact(n_anchors=1500, seed=k, n_draws=4)(ev, m)["loss"] for k in range(8)]).std()
    assert v4 < v1 and torch.isfinite(four(ev, m)["loss"]) and torch.isfinite(one(ev, m)["loss"])


def test_tv_wrapper_forwards_schedules():
    obj = build("ats_exact", h=1.0, tau=1.0, n_anchors=500, tv_weight=0.003)
    assert isinstance(obj, Regularized)
    obj.set_bandwidth(3.0); obj.set_tau(0.5)
    assert obj.base.h == 3.0 and obj.base.tau == 0.5
    assert not isinstance(build("ats_exact", h=1.0), Regularized)             # default: no wrapper


def test_ats_tau_changes_score():
    ev, m = _scene()
    o = AnchoredExact(n_anchors=None, seed=0)
    a = float(o(ev, m)["score"]); o.set_tau(0.25); b = float(o(ev, m)["score"])
    assert a != b
