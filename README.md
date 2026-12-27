# Anchored Transport Likelihood (`atl`)

Self-supervised optical flow for event cameras. We train a network to estimate motion **without any motion labels**,
using a different training score: the **anchored transport score**.

| I want to... | Go to |
|---|---|
| understand the project, from zero | read this page top to bottom |
| run the training | [docs/RUNNING.md](docs/RUNNING.md) |
| know what each file does | [docs/CODE_MAP.md](docs/CODE_MAP.md) |
| see every measured number | [docs/RESULTS.md](docs/RESULTS.md) |
| read the proofs | [docs/theory/](docs/theory/README.md) |
| see what was planned before each test | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| work on this with Claude Code | [CLAUDE.md](CLAUDE.md) |

**Status, 24 December 2026, in three lines.**
1. On flickering night scenes, a public network trained with a sharpness loss has 21 px error; ours has about 2 px.
2. We are **not** the best known method: Guo et al. (ICCV 2025) is as good or better locally, and much better on the public test set as reported.
3. No full-length training run of ours has finished, and nothing has been submitted to the public test server.

---

**Running the experiments:** [run/README.md](run/README.md), numbered steps with their logs.

## 1. The basics

**Event camera.** A normal camera takes pictures at fixed times. An event camera has no pictures: each pixel reports,
on its own, the moment its brightness changes. One report is an **event**:

    event = (x, y, t, p)
    x, y : which pixel
    t    : when, to the microsecond
    p    : polarity, +1 if it got brighter, -1 if darker

A 100 ms window of driving data holds about a million events.

**Optical flow.** For each pixel, how far and in which direction did the scene move during the window? We write the
motion as a velocity `v = (vx, vy)` in pixels per window. Here the motion is a straight line inside one window:

    position of an event at another time s :   x(s) = x + v * (s - t)          (time runs 0 to 1 in the window)

**Supervised vs self-supervised.** Supervised training needs the true flow (from a LiDAR, expensive, imperfect, and
missing at night on many recordings). Self-supervised training uses only the events. It needs a **score** that is
high when the guessed motion is right. The score is the whole research question.

**How we measure error** (only for evaluation, never for training):

    EPE = average length of (predicted flow - true flow), in pixels. Lower is better.
    AE  = average angle between them, in degrees.
    3PE = percent of pixels with an error above 3 px.

## 2. The usual score, and where it breaks

**Contrast maximisation.** Events are made by edges. If the motion guess is right, moving every event back to one
common time `t_ref` stacks each edge's events on top of each other, giving a sharp image:

    image(z) = sum over events j of  K( z - x_j(t_ref) )          K : a small blob
    score    = sharpness of image      (for example the average size of its gradient)

MotionPriorCMax (MPCM, ECCV 2024) is the standard modern version; its loss is `1 / mean |gradient of image|` plus a
small smoothness term.

**The weakness.** The score only asks "is the picture sharp?". Any way of squeezing events together makes it sharper,
whether or not that is the true motion. Events that no motion caused give it room to do this. At night, street lamps
flicker 100 times a second and fill whole regions with such events. Measured here:

| 30 night windows | MPCM's public network | ours |
|---|---|---|
| recording unchanged | 19.15 px | 2.23 px |
| the 100 Hz rhythm removed by jittering event times | 7.89 px | 2.31 px |
| same amount of jitter, rhythm kept | 18.62 px | 2.29 px |

So the flicker rhythm causes a large part of the failure. It is not all of it: without the rhythm MPCM is still at
7.9 px, where dense areas of events give a sharpness score almost nothing to hold on to.

## 3. Our score

**Idea.** Do not move the data we are judging. Keep each real event where it was recorded, and ask: *did the other
events, moved to this event's own time, predict it there?*

For event `i`, move every other event `j` to time `t_i` and lay a blob on each:

                     sum over j != i of  K_h( x_i - x_j(t_i) )
    rho_i(x_i)  =   -------------------------------------------
                                      W_i

    x_j(t_i) = x_j + v * (t_i - t_j)                       event j moved to the time of event i
    K_h(d)   = exp( -|d|^2 / (2 h^2) ) / (2 pi h^2)        a Gaussian blob of width h pixels
    W_i      = how many events could have contributed      (so that rho is a density)

    score = average over events i of  log( eps + rho_i(x_i) )
    loss  = - score

* `log`: an event that was predicted nowhere costs a lot; squeezing many events onto one spot gains nothing for the
  events that are left unexplained.
* `j != i`: an event may not predict itself.
* `eps`: a small constant so that `log` never receives zero.
* `h` starts at 4 px (coarse, finds large motion) and shrinks to 1 px over the first 30% of training.

**The marked version (what we use now).** Let an event be predicted only by events of the **same polarity**, still
divided by the count of all events:

                        sum over j != i with p_j = p_i of  K_h( x_i - x_j(t_i) )
    rho_i(x_i, p_i) =   ----------------------------------------------------------
                                              W_i

This equals `log(density at x_i) + log(probability of polarity p_i there)`. A motion must now carry brighter-events
onto brighter-events and darker onto darker. In our 5-seed test it lowered error from 3.84 to 3.23 px by day and
from 2.58 to 1.96 px at night, better in every seed.

**What the code adds** (details in [atl/objectives/ats.py](atl/objectives/ats.py)):
a correction for content that enters or leaves the picture during the window (`visibility`); the 1/12 pixel spread of
integer pixel positions folded into the blob width (`det_sources`); and a weak smoothness term on the flow
(weight 0.003, the same value MPCM uses).

## 4. What the theory says

Assume each scene point fires at a steady relative rate and stays in view ("stationarity"), events are independent,
and nothing leaves the picture. Then:

    score(motion) = - (uncertainty of the data itself) - (mismatch between data and prediction)

The first part does not depend on the motion. The mismatch (a KL divergence) is never negative and is zero when the
prediction equals the data. Therefore **the true motion gets the best possible score, at every blob width h**. A score
with this property is called *proper*. Sharpness, entropy and variance scores do not have it; we give
counterexamples.

| Statement | Status |
|---|---|
| The true motion is a best answer (both versions of our score) | proved, under the assumptions above |
| Squeezing events together is never rewarded | proved, under the same assumptions |
| With flicker fixed to the scene, a wrong motion can gain only a little, less the faster the flicker | proved for the unmarked score; needs the same assumptions otherwise |
| Polarity removes wrong answers that position alone allows | only under non-ideal conditions |
| "Polarity can only help under flicker" | **false**, counterexample |
| "Comparing against raw events explains why some losses survive flicker" | **does not hold** as a general principle |
| Why polarity helps in our night test | **not explained** |
| We are more robust than MPCM to hot pixels or random noise | **not proved**; in a noise test we were not |

The code is not exactly the theorem: the blob is cut off at 3h, the visibility correction is applied in a simpler way
than the proof needs, and motion is assumed straight within a window. Full text: [docs/theory/](docs/theory/README.md).

## 5. The system

    events (100 ms) -> voxel grid (15 time bins x 480 x 640) -> U-Net -> velocity per 4x4 patch -> score -> gradient

* **Network:** the same 5-level U-Net as MPCM (about 31 million weights).
* **Motion:** one straight trajectory per 4x4 pixel patch, smoothly interpolated in between.
* **Data:** DSEC (driving, Switzerland). 24 training recordings, 14,317 windows of 100 ms. No flow labels are used.
* **Day evaluation:** `zurich_city_05_b`, `11_c`, 1212 windows.
* **Night evaluation:** `zurich_city_09_a`, `10_a`, `10_b` (some tests add `01_a`), not used for training.
* **Public test set:** 7 recordings whose truth is hidden on the DSEC server.

## 6. What we have measured

All numbers below are **our own local evaluation**, EPE in px. Full list: [docs/RESULTS.md](docs/RESULTS.md).

| Full networks | day | night |
|---|---|---|
| Guo et al. (their public weights) | 1.70 | **1.72** |
| MPCM (official weights) | 1.73 | 21.18 |
| ours, unmarked score, 20-epoch continuation of an interrupted run | 1.85 | 1.96 |

| Public test server, as reported in the papers | EPE |
|---|---|
| Guo et al. 2025 | 1.78 |
| Paredes-Valles et al. 2023 | 2.33 |
| MotionPriorCMax 2024 | 3.20 |
| ours | not submitted |

**Adapting a network to new night data without labels** (MPCM's network, 1000 steps, 3 seeds; night / day):

| adapted with | night | day |
|---|---|---|
| nothing | 23.06 | 1.75 |
| MPCM's own loss | 51.09 | 2.44 |
| refreshing BatchNorm statistics only | 34.88 | 2.17 |
| ours, unmarked | 2.06 | 2.90 |
| ours, marked | 2.01 | 2.03 |

Night is repaired. Day gets 16% worse, more than the 10% limit we had set in advance, so this test formally
**did not pass**.

**Same network, only the loss changed** (short 4,500-step runs, 3 seeds):

| loss | day | night |
|---|---|---|
| sharpness (MPCM) | 6.72 | 53.32 |
| ours, marked | **3.01** | **1.74** |
| sharpness + 16 px output smoothing | 5.97 | 3.46 |
| ours, marked + 16 px output smoothing | 6.82 | 4.16 |

Read the third row carefully: **smoothing the output removes most of the night failure of the sharpness loss.** So
"sharpness losses fail at night" is only true without smoothing. Ours is still better, without it.

**Tried and dropped** (kept so nobody repeats them):

| Idea | What happened |
|---|---|
| Our score picks the truth better than MPCM's on single windows | not supported |
| Mixing two networks tile by tile, using our score as the judge | failed on fresh recordings, sometimes badly |
| Weighting each source event by how long it is visible | training got worse (6.36 vs 3.84 px) |
| Random noise explains the MPCM failures | refuted: MPCM degraded no more than we did |
| Adding Guo's brightness term to our loss or MPCM's | every attempt collapsed to "no motion"; their training code is not public |

## 7. How training was made fast

At the start one training step took 31 s: about 16 days per run. It now takes 2.3 to 2.4 s on one RTX 5090.

**The hard part** is the sum over pairs: a window has about a million events, so all pairs would be 10^12 terms.
Only events within 3h pixels matter, so the pairs are found with a grid.

| Change | What it does | Where |
|---|---|---|
| Custom CUDA pair kernel | sorts events into small cells; visits only the cells a blob can reach | [csrc/atl_cuda_pairs.cu](csrc/atl_cuda_pairs.cu) |
| Packed memory layout | one 16-byte read per candidate (position and velocity together) | same |
| Two speed tiers | the fastest 1% of events no longer force everyone to search a wide radius | same |
| No self-test inside the loop | the event's own term is subtracted afterwards by formula | same |
| Source-centred backward pass | gradients without atomic writes | same |
| Loss one sample at a time | memory stays flat while the network still sees the whole batch; same loss and gradient | `loss_chunk` in [atl/train/trainer.py](atl/train/trainer.py) |
| One origin solve per event | the visibility correction stopped repeating it 16 times | [atl/objectives/ats.py](atl/objectives/ats.py) |
| RAM cache (short runs only) | stops the GPU waiting for disk | [atl/data/ram_cache.py](atl/data/ram_cache.py) |

The new kernel was checked against a slow brute-force version: same loss to 3e-5, gradient direction agreeing to
0.9999. These are engineering gains built from known methods (cell lists, packed layouts); we claim no new algorithm.

Where a step's time goes (at h = 2.86): network 0.75 s, finding neighbours 0.54 s, pair sums 0.47 s, visibility
0.29 s.

## 8. Where this stands and what would make it a paper

**Solid:** the proofs of properness; the flicker intervention; the night repair of MPCM's network without labels.

**Weak or open:**
* Guo et al. does not fail at night, and is better than us.
* Output smoothing alone takes away most of the night advantage.
* The night sets come from one city and one camera. A second dataset (MVSEC) has no loader here yet.
* No full run, no test submission, one or a few seeds in most tests.

**Next runs, in order** (commands in [docs/RUNNING.md](docs/RUNNING.md)):
1. Ours, full length, 3 seeds.
2. MPCM, full length, 3 seeds.
3. The threatening control: MPCM loss with 16 px smoothing, full length. If it matches us at night, the night claim goes.
4. One test-server submission with the settings frozen beforehand.

## 9. Words used here

| Word | Meaning |
|---|---|
| window | a 100 ms slice of events |
| IWE | image of warped events: the picture made after moving events to one time |
| CMax | contrast maximisation, the sharpness family of losses |
| MPCM | MotionPriorCMax |
| ATS | anchored transport score, ours |
| marked | the version that also scores polarity |
| anchor | the event being judged |
| source | an event used to predict it |
| proper | the true motion gets the best possible score |
| proxy run | a short 4,500-step training used to compare settings |
| adaptation | continuing training on new recordings without labels |

Third-party code and its licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Older notes from earlier stages,
partly wrong, are in [docs/archive/](docs/archive/README.md).
