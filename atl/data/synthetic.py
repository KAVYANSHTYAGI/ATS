"""Synthetic DVS simulator with an *exact* ground-truth motion.

Model (what makes the ground truth the truth)
---------------------------------------------
* Motion: an autonomous velocity field v(x; theta) from :mod:`atl.motion.parametric`, integrated *exactly*
  (``mode="exact"``: closed-form matrix exponential for affine fields).  Phi_{s->t} is its flow map (group
  property Phi_{t->u} o Phi_{s->t} = Phi_{s->u}).
* Scene: brightness constancy.  The luminance image at time t is  L(x, t) = L0(Phi_{t->0}(x))  where L0 is an
  analytic texture defined on all of R^2, so it can be evaluated wherever the inverse flow lands.
* Sensor: every pixel (integer coordinates = pixel centres) watches log-luminance  l(x, t) = log L(x, t)  and
  fires an event each time l has moved one contrast threshold C_x away from its reference level, then moves the
  reference by that threshold (so several events can fire inside one time step).  C_x = C (1 + sigma_C eps_x)
  models threshold mismatch.  The reference starts at a random phase in (l_0 - C/2, l_0 + C/2].  Event times are
  linearly interpolated inside the time step in which the level is crossed.  Optional uniform shot noise.
* Ground-truth flow: ``flow_gt[:, y, x] = Phi_{0->1}(x, y) - (x, y)`` (pixel displacement over the window, (x, y)
  channel order) -- exactly :meth:`atl.motion.base.Motion.flow_field`, the quantity the benchmark scores.

Randomness: ``seed`` fixes the *scene* (texture); ``event_seed`` (default: ``seed``) fixes the sensor realisation
(thresholds, initial phases, noise, subsampling).  Same ``seed`` with a different ``event_seed`` therefore gives a
fresh realisation of the same scene and motion, which is what held-out tests need.

Time in the returned events is normalised to [0, 1] (one window); the window lasts ``duration`` seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch

from ..core.events import EventPacket
from ..motion.parametric import Affine, Sim2, Translation, TranslationZoom, Zoom

KINDS = {"translation": Translation, "zoom": Zoom, "translation_zoom": TranslationZoom, "sim2": Sim2,
         "affine": Affine}


# ---------------------------------------------------------------------------------------------------------------
class Texture:
    """Analytic log-luminance texture on R^2: L0(x) = 0.5 + 0.45 tanh(g(x)),  g = sum_i a_i s_i(x).

    ``s_i`` is either an anisotropic Gaussian blob or a soft disc (sigmoid of the signed radius), so the image has
    both smooth and edge-like structure.  L0 lies in (0.05, 0.95), hence log L0 is bounded and smooth.
    """

    def __init__(self, rng: np.random.Generator, box: Sequence[float], n_shapes: int = 40,
                 size_range=(2.0, 8.0)):
        x0, y0, x1, y1 = box
        n = int(n_shapes)
        self.c = np.stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)], 1)            # centres
        self.amp = rng.uniform(0.6, 1.6, n) * rng.choice([-1.0, 1.0], n)
        self.is_disc = rng.random(n) < 0.5
        s = np.exp(rng.uniform(np.log(size_range[0]), np.log(size_range[1]), (n, 2)))      # per-axis size
        self.size = s
        self.rot = rng.uniform(0, np.pi, n)
        self.edge_w = rng.uniform(0.3, 1.0, n)                                              # disc edge softness

    def g(self, xy: torch.Tensor) -> torch.Tensor:
        """Sum of shape functions at points ``xy`` (N, 2), float64."""
        c = torch.as_tensor(self.c, dtype=torch.float64, device=xy.device)
        d = xy.to(torch.float64)[:, None, :] - c[None]                                      # (N, n, 2)
        cs, sn = np.cos(self.rot), np.sin(self.rot)
        cs = torch.as_tensor(cs, dtype=torch.float64, device=xy.device)
        sn = torch.as_tensor(sn, dtype=torch.float64, device=xy.device)
        u = d[..., 0] * cs + d[..., 1] * sn                                                 # rotated coords
        v = -d[..., 0] * sn + d[..., 1] * cs
        sz = torch.as_tensor(self.size, dtype=torch.float64, device=xy.device)
        q = (u / sz[:, 0]) ** 2 + (v / sz[:, 1]) ** 2                                       # normalised radius^2
        blob = torch.exp(-0.5 * q)
        w = torch.as_tensor(self.edge_w, dtype=torch.float64, device=xy.device)
        disc = torch.sigmoid((1.0 - torch.sqrt(q + 1e-12)) * sz.mean(1) / w)
        isd = torch.as_tensor(self.is_disc, device=xy.device)
        s = torch.where(isd[None], disc, blob)
        amp = torch.as_tensor(self.amp, dtype=torch.float64, device=xy.device)
        return (s * amp[None]).sum(1)

    def luminance(self, xy: torch.Tensor) -> torch.Tensor:
        """L0 at ``xy`` (N, 2)."""
        return 0.5 + 0.45 * torch.tanh(self.g(xy))

    def log_luminance(self, xy: torch.Tensor, chunk: int = 20000) -> torch.Tensor:
        """log L0 at ``xy`` (N, 2), evaluated in chunks to bound memory."""
        out = [torch.log(self.luminance(xy[i:i + chunk])) for i in range(0, xy.shape[0], chunk)]
        return torch.cat(out) if out else xy.new_zeros(0, dtype=torch.float64)


@dataclass
class SimSample:
    """Result of :func:`simulate`."""
    events: EventPacket
    motion: object                    # the true motion (exact transport)
    theta: np.ndarray
    flow_gt: torch.Tensor             # (2, H, W), (x, y) channel order, pixels per window
    kind: str
    texture: Texture
    meta: dict = field(default_factory=dict)


def _scene_box(motion, H: int, W: int, margin: float = 6.0) -> list:
    """Bounding box of the region of the t=0 plane that the image sees during the window: transport a boundary
    grid of the image from several times back to 0 and take min / max (the texture lives there)."""
    gx = torch.linspace(-margin, W - 1 + margin, 17)
    gy = torch.linspace(-margin, H - 1 + margin, 17)
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    xy = torch.stack([xx, yy], -1).reshape(-1, 2)
    b = torch.zeros(xy.shape[0], dtype=torch.long)
    pts = []
    with torch.no_grad():
        for tk in torch.linspace(0, 1, 9):
            pts.append(motion.transport(xy, torch.full((xy.shape[0],), float(tk)), 0.0, b))
    p = torch.cat(pts)
    return [float(p[:, 0].min()) - margin, float(p[:, 1].min()) - margin,
            float(p[:, 0].max()) + margin, float(p[:, 1].max()) + margin]


def simulate(kind: str, theta: Sequence[float], H: int = 96, W: int = 128, n_steps: int = 100, seed: int = 0,
             max_events: Optional[int] = None, event_seed: Optional[int] = None, n_shapes: int = 40,
             threshold: float = 0.2, threshold_sigma: float = 0.1, noise_rate: float = 0.0,
             duration: float = 0.1) -> SimSample:
    """Render a scene moving under motion ``kind`` / ``theta`` and run the per-pixel DVS model (see module doc).

    Args:
        kind: ``translation`` (theta = tx, ty), ``zoom`` (h), ``translation_zoom`` (tx, ty, h), ``sim2``
            (tx, ty, s, w) or ``affine`` (tx, ty, a11, a12, a21, a22); velocities in pixels per window.
        n_steps: time samples per window (crossing times are interpolated linearly between them, so use enough
            steps that the per-step displacement is well below the texture scale).
        max_events: if set, keep a uniformly random subset of at most this many events.
        noise_rate: expected number of uniform shot-noise events per pixel per window.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {sorted(KINDS)}")
    theta_np = np.asarray(theta, dtype=np.float64)
    cls = KINDS[kind]
    motion = cls(1, H, W, mode="exact", init=torch.tensor(theta_np[None], dtype=torch.float32))
    motion.requires_grad_(False)
    if theta_np.size != cls.n_params:
        raise ValueError(f"{kind} needs {cls.n_params} parameters, got {theta_np.size}")
    event_seed = seed if event_seed is None else event_seed
    rng_scene = np.random.default_rng([int(seed), 0])
    rng_ev = np.random.default_rng([int(event_seed), 1])

    tex = Texture(rng_scene, _scene_box(motion, H, W), n_shapes=n_shapes)

    # ---- log-luminance at every pixel for t_k = k / n_steps:  l_k(x) = log L0( Phi_{t_k -> 0}(x) ) -------------
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    xy = torch.stack([xs, ys], -1).reshape(-1, 2)
    b0 = torch.zeros(xy.shape[0], dtype=torch.long)
    levels = []
    with torch.no_grad():
        for k in range(n_steps + 1):
            src = motion.transport(xy, torch.full((xy.shape[0],), k / n_steps), 0.0, b0)
            levels.append(tex.log_luminance(src))
    lum = torch.stack(levels).numpy()                                                        # (n_steps+1, H*W)

    # ---- per-pixel threshold model ------------------------------------------------------------------------------
    n_pix = H * W
    C = threshold * np.clip(1.0 + threshold_sigma * rng_ev.standard_normal(n_pix), 0.2, None)
    ref = lum[0] + C * (rng_ev.random(n_pix) - 0.5)                                         # random initial phase
    xs_i = np.tile(np.arange(W), H)
    ys_i = np.repeat(np.arange(H), W)
    ex, ey, et, ep = [], [], [], []
    for k in range(1, n_steps + 1):
        l0, l1 = lum[k - 1], lum[k]
        d = l1 - ref
        n = np.floor(np.abs(d) / C).astype(np.int64)                                         # crossings this step
        idx = np.nonzero(n > 0)[0]
        if idx.size == 0:
            continue
        s = np.sign(d[idx])
        reps = n[idx]
        pix = np.repeat(idx, reps)
        sgn = np.repeat(s, reps)
        j = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps) + 1              # 1..n per pixel
        level = ref[pix] + sgn * j * C[pix]
        frac = np.clip((level - l0[pix]) / (l1[pix] - l0[pix]), 0.0, 1.0)
        ex.append(xs_i[pix]); ey.append(ys_i[pix]); ep.append(sgn)
        et.append((k - 1 + frac) / n_steps)
        ref[idx] += s * n[idx] * C[idx]
    if ex:
        ex, ey, et, ep = (np.concatenate(a) for a in (ex, ey, et, ep))
    else:
        ex = ey = np.zeros(0, np.int64); et = np.zeros(0); ep = np.zeros(0)
    n_signal = int(et.size)

    # ---- optional uniform shot noise ----------------------------------------------------------------------------
    if noise_rate > 0:
        m = rng_ev.poisson(noise_rate * n_pix)
        ex = np.concatenate([ex, rng_ev.integers(0, W, m)]); ey = np.concatenate([ey, rng_ev.integers(0, H, m)])
        et = np.concatenate([et, rng_ev.random(m)]); ep = np.concatenate([ep, rng_ev.choice([-1.0, 1.0], m)])

    # ---- subsample, sort by time ------------------------------------------------------------------------------------
    if max_events is not None and et.size > max_events:
        keep = rng_ev.choice(et.size, int(max_events), replace=False)
        ex, ey, et, ep = ex[keep], ey[keep], et[keep], ep[keep]
    order = np.argsort(et, kind="stable")
    ev = EventPacket.from_arrays(ex[order], ey[order], et[order], ep[order], H, W, duration=duration,
                                 normalize_time=False)
    flow_gt = motion.flow_field(1, H, W)[0].detach()
    return SimSample(ev, motion, theta_np, flow_gt, kind, tex,
                     {"n_signal": n_signal, "n_total": int(et.size), "seed": seed, "event_seed": event_seed,
                      "duration": duration})
