# Mains flicker: why the focus loss can prefer a wrong flow, and what protects ATS

Companion to `paper_theory.md` (Theorems A, B2, E, F1, assumption (S)) and `paper_theory_noise.md` (N1 to N5). Scripts and logs: `theory_scripts/flicker/`.
Simulations use the repository's loss code on small synthetic scenes (192x192), on the CPU. They check formulas; they are not evidence about DSEC. Section 6 (real tiles) is marked as real data.

| # | Claim | Status |
|---|---|---|
| K1 | ATS: a common rate factor a(t) cancels; the truth stays optimal at every bandwidth | **proved**, population, full kernel, no visibility factor; only for flicker with the *same* spatial pattern as the other events |
| K2 | ATS: with any scene-attached flicker (spatially varying, several lamps, any phase) a wrong motion gains at most (2/n)·(temporal variation of the log ratio) minus a KL penalty, n = flicker cycles per window | **proved** |
| K3 | Hence gain O(1/n²) and shift of the optimum O(1/n) in a motion family with linear/quadratic bounds | **proved conditionally**; both rates seen in simulation |
| K4 | Focus and variance: no *rigid* wrong translation beats the truth, bursts or not | **proved** (population): the stroboscopic explanation is **false** |
| K5 | Focus: on area-filling events a wrong translation is *free* until it reaches the width of the area; on edges it is not | **proved** (1-D sections, rectangles, convex regions, before 2-D blur) |
| K6 | Focus: a local herding motion strictly beats the truth inside a flicker area, with an explicit density threshold | **proved** for the focus term; the full loss needs condition (★) |
| K7 | "The 100 Hz timing is what fools the focus loss" | **not supported by the theory; contradicted in simulation**: removing the 100 Hz and keeping density and pattern changes almost nothing |
| K8 | "Flicker is more regular than noise, hence more harmful" | true in simulation, **refuted on real tiles** as an explanation |
| K9 | Variance: no free valley, but herding rewarded at every density | **proved** |

**Main message.** Flicker fills *areas* with dense, scene-attached events. A sharpness loss is almost blind to where an area is moved and is paid for breaking the area into ridges. ATS compares densities over position given time, so
fast flicker nearly averages out of its comparison. The harm to the focus loss comes from density and spatial layout, not from the 100 Hz rhythm itself.

---

## 0. Model

**Labels.** The label y of an event at (x,t) is its position at time 0 along the true motion. ν_t(y) is the total event rate in label coordinates, both polarities. Λ = ∬ν, π(t) = ∫ν_t dy/Λ, p_t = ν_t/(Λπ(t)), and p̄(y) = ∫ν_t(y)dt/Λ = ∫π p_t dt.

    ν_t(y) = m(y) + Σ_l a_l(t − φ_l(y)) f_l(y),     a_l periodic with period P = 1/n of the window (n = 10 for 100 Hz and 100 ms).

m is ordinary motion events with constant rate along trajectories, f_l the pattern of lamp l, φ_l a phase lag that may differ from pixel to pixel.

**What f is, physically.** An ideal logarithmic pixel sees log(reflectance) + log(illumination). One lamp then produces the *same* log modulation at every pixel it lights, whatever the local intensity. So the assumption "flicker events are proportional to
local intensity" does not follow from the ideal pixel. It comes from (i) the ratio of flickering to steady light at that point and (ii) pixel bandwidth, which falls with intensity (v2e, arXiv 2006.07722; Graca et al., arXiv 2304.04706).
Both are functions of the scene point to first order, so f_l(y) is scene-attached. Pixel-to-pixel *threshold mismatch* is not: it gives a sensor-fixed part, which is the dangerous case in 1.5.

---

## 1. ATS under flicker

### 1.1 What the code normalises
`AnchoredExact` returns log(ε + S_i/(W_i·2πh²)). S_i sums the kernel over all sources transported **to the anchor's own time**; W_i = `window_counts` is the number of sources in the lag window, *not* a rate at the anchor's time.
Both numerator and denominator count each source once, whatever its time. So S_i/W_i estimates q_t(x) = ∫w(t−s)π(s)(T_{s→t})_#p_s(x)ds / ∫w(t−s)π(s)ds: a density over x that integrates to 1 for each t. No conditioning per time slice is needed. With τ = 1 (all DSEC configs), w ≡ 1.

### 1.2 Theorem K1 (global modulation cancels)
**Assumptions.** Rate λ_t(x) = a(t)m_t(x), a ≥ 0 bounded; m satisfies (S): m_t = (T*_{s→t})_#m_s. Full Gaussian kernel, h > 0, no visibility factor.
**Statement.** π(t) = a(t)/∫a and p_t is the same as for a ≡ 1. The truth attains the upper bound of S_h for every h > 0 (up to log(1+δ_ε) with the floor). If a > 0 a.e. the tie set is exactly that of Theorem A, so it does not depend on a.
If a vanishes on a set of times, the same holds for times in {a > 0}, provided these cannot be split into two parts more than τ apart.

*Proof.* ∫m_t is constant in t, so p_t = m_t/∫m_t, without a, and (S) holds for p_t. The time density enters Theorem A only through the measure π, which is arbitrary there. For the tie set, the proof of A(iv) uses the quadratic form ∬π(t)π(s)w(t−s)(g(t)−g(s))²,
which forces g(s) = g(t) for π⊗π-almost all pairs with |s−t| < τ; the condition on {a > 0} allows chaining. ∎

**Plain sentence.** If the lamp only makes all events come and go together, our score cannot see it.

**Limits.**
* *The flaw to avoid in the paper.* The statement needs flicker and motion events to share one spatial pattern. Real flicker has its own pattern. K1 alone does not cover DSEC; K2 does.
* Between bursts the motion is constrained only by the motion model.
* *Visibility factor.* Theorem F1 allows a common factor n_t. The code uses event counts in 16 slices. For a trajectory crossing the border once, its visible share e is wrong by at most the share s of the largest slice, so the log changes by at most s/(e−s) (when e > s). With 20 ON/OFF bursts s is about 0.05 to 0.1.
  This affects only content crossing the border. The separate defect of F1 (correction applied at the anchor, not at the source) remains.

### 1.3 Theorem K2 (flicker averaging: any pattern, several lamps, any phases)
**Assumptions.** w ≡ 1; full kernel, h > 0; floor ε ≥ 0; ν_·(y) periodic with period P = 1/n, n ≥ 1, for a.e. y (phases may differ between points and lamps). Motion θ fixed. Put

    G_t(y) = ( G_h * log[(ε + Q^θ_t)/(ε + Q*_t)] )(T*_{0→t}y),   Q_t = smoothed transported mixture (so Q*_t = (T*_{0→t})_#p̄ * G_h),

assumed absolutely continuous in t and integrable, with TV_t[G(y)] = ∫₀¹|∂_tG_t(y)|dt.
**Statement.**

    S(θ) − S(θ*) ≤ −D_ε(θ) + (2/⌊n⌋) ∫ p̄(y) TV_t[G(y)] dy,        D_0(θ) = ∫π KL(Q*_t ‖ Q^θ_t)dt ≥ 0,   D_ε ≥ −log(1+δ_ε(Q*)).

*Proof.* The anchor law is P_t = (T*_{0→t})_#p_t * G_h, so S(θ) − S(θ*) = ∫∫π(t)p_t(y)G_t(y)dy dt. Write π p_t = π p̄ + r. The p̄ part is ∫π∫Q*_t log[(ε+Q^θ)/(ε+Q*)] = −D_ε, bounded as in Prop. A.2.
For the r part let B(t,y) = ∫₀ᵗ r(s,y)ds. Then B(0,y) = 0 and B(1,y) = p̄(y) − p̄(y) = 0, so integration by parts gives ∫∫rG = −∫∫B ∂_tG.
It remains to show |B| ≤ 2p̄/⌊n⌋. Let U(t,y) = ∫₀ᵗν_s(y)ds/Λ, so U(1,·) = p̄. Write U = c(y)t + o(t,y) with c the mean rate over a period; o is periodic, o(0) = 0, and since U is non-decreasing the range of o has width at most Pc(y).
There are ⌊n⌋ complete periods, so p̄ ≥ ⌊n⌋Pc, i.e. Pc ≤ p̄/⌊n⌋. Hence |U(t,y) − t p̄(y)| = |o(t) − t·o(1)| ≤ p̄(y)/⌊n⌋. Integrating over y, |Π(t) − t| ≤ 1/⌊n⌋ for Π(t) = ∫₀ᵗπ.
Since B = U − Πp̄ = (U − t p̄) − (Π − t)p̄, |B| ≤ 2p̄/⌊n⌋. ∎

For rates that are not periodic the same proof holds with sup_t|B(t,y)| in place of 2p̄/⌊n⌋.

**Corollary K3 (rates).** Let θ_A be a family with ε = 0, D(θ_A) ≥ κA² and ∫p̄ TV_t[G]dy ≤ cA. Then every θ_A that beats the truth has A ≤ 2c/(κ⌊n⌋), and the gain is at most c²/(κ⌊n⌋²).
*Proof.* Maximise −κA² + 2cA/⌊n⌋. ∎ κ and c are scene quantities; we do not claim uniform values. κ = 0 along ties of Theorem A (for example tangential motion on a uniform edge).

**Why this is much stronger than Theorem E.** E charges the price Γ ≤ I(t;Y*) of the truth not matching the changing mixture. For flicker, with Z = "flicker or not", β(t) the flicker share, β̄ = ∫πβ and one pattern f: t → Z → Y* is a Markov chain, so

    Γ ≤ I(t;Z) ≤ Var_π(β)/(β̄(1−β̄)),    and also Γ ≤ Var_π(β)·∫(f−m)²/p̄   (p̄ = (1−β̄)m + β̄f; zero if f = m).

(KL ≤ χ².) This price does **not** shrink with n. K2 says that a wrong motion cannot *collect* it: motions vary slowly in time, the flicker does not.

**Check** (`avg1d_fine.py`: 1-D, 80% of the events are flicker with its own pattern, wrong speeds, worst of 4 phases). The bound held at all 2,040 speed/phase/n settings of each lag case. Γ was 0.061 nats throughout (`avg1d.log`).

| n | common phase: best wrong speed, gain | phase lag growing across the scene: best wrong speed, gain | gain·n² (lagged) |
|---|---|---|---|
| 1 | −0.16 px/window, 7.3e-6 nats | 3.0, 2.3e-3 | 2.3e-3 |
| 2 | −0.04, 9.7e-7 | 1.0, 3.5e-4 | 1.4e-3 |
| 5 | 0.01, 1.2e-7 | −0.30, 5.9e-5 | 1.5e-3 |
| 10 | −0.01, 2.8e-8 | −0.15, 1.5e-5 | 1.5e-3 |
| 20 | 0, 0 | −0.07, 3.6e-6 | 1.4e-3 |

The rates 1/n and 1/n² appear cleanly. The bound's constant is loose: 0.048 nats against a true value of −0.006 at a speed error of 3 px, n = 10.

**Plain sentence.** Lamps blinking ten times per window can move our optimum only by a tiny amount, even if they light different places at different phases, because a smooth motion cannot follow the blinking.

### 1.4 Finite samples and power
The finite-sample defect of N5 (at most 1/n_e plus an exponentially small term) is per anchor and stays small in dense flicker, if events are independent given the rates. But *power* falls: a uniformly lit area carries no motion information, and its anchors dilute the mean score.
In `cands.py` a 30 px error costs 0.04 nats on weak texture against 0.5 on separated blobs.

### 1.5 When ATS is NOT robust
1. **Flicker slower than about one window** (n < 1 to 2; beating or dimming lamps, lightning, headlights sweeping past). K2 is void. Theorem E.2a's example then applies: activity that drifts is followed.
2. **Flicker pattern fixed on the sensor** (threshold mismatch, saturated or hot pixels). The pattern moves relative to the scene, so its label-rate is not periodic. 1-D check, true speed 30 px/window, sensor-fixed uniform area with per-pixel gain variance ν² (`sensorfixed.py`): truth recovered for shares 0.1 to 0.5 at every ν² ≤ 1;
   at share 0.8 the best speed was 28 for ν² ≤ 0.3 and **0** for ν² = 1. So failure needs a dominant share and strong mismatch.
3. **Patterns moving with a light source rather than the surface:** shadows, reflections on wet roads or car bodies.
4. **Motion models able to follow the blinking.** TV_t[G] grows with temporal frequency; a trajectory model with ten or more temporal coefficients makes K2 empty. The K = 1 prior is part of the protection.
5. **Short windows or small τ.** With τ below a few flicker periods Q*_t itself oscillates and the proof does not apply.
6. **Readout saturation**, which drops events in bursts in a position-dependent way.
7. **Pure uniform flicker:** not rewarded, but no information either; the regulariser and sampling noise decide (2.5, last row).
8. **Optimising over θ.** K1 to K3 are for fixed θ in the population. In `opt.py` ATS drifted 1.2 to 1.4 px on edges alone while its own loss improved, i.e. it fitted sampling noise.

---

## 2. The focus loss under flicker

Notation of the noise note: λ = events/px/polarity/window, κ = 1.815, C₁ = 11.61, w_r(t) = 1−|t−r|. In a flicker area each polarity fires in bursts at t_1..t_n with shares b_k (Σb_k = 1). m₂ᵇ(r) = Σb_k w_r(t_k)², m₀ᵇ(r) = Σb_k w_r(t_k). F is the mean image of one unit of flicker events.

### 2.1 Theorem K4 (no rigid wrong motion wins; the stroboscope idea is false)
Let R(I) be any translation-invariant norm or seminorm of the mean image (L1 or L2 gradient, or the L2 norm of contrast), with no mass lost. If the wrong motion moves every burst rigidly, by δ_k, then R(Σ_k c_k τ_{δ_k}F) ≤ Σ_k c_k R(F) = R(truth), c_k = b_k w_r(t_k).
In general, for warps T_k: R(θ) ≤ Σ_k c_k R(T_k#F), so **a wrong motion can beat the truth only if it makes at least one single burst sharper than the true picture**, i.e. if it deforms.
*Proof.* Triangle inequality and homogeneity. ∎

* Each burst is a complete snapshot of the lit area, so jumping by one texture period between bursts gives a *tie* at best, never a gain.
* This agrees with E-VLC (arXiv 2504.18521), which reports that contrast maximisation still helps to estimate motion with flickering LEDs in view. The danger lies in dense, deformable flow.
* Limit: a statement about the mean image. Shot noise and pixel rounding can tip exact ties. In `cands.py` zero motion beat the truth by 3 to 12% on flat or weakly textured areas with integer pixels: an unwarped event skips the bilinear blur (noise note, 1.7).

### 2.2 Theorem K5 (total variation is blind to moving an area)
**Statement.** (1-D) Let F be the indicator of an interval of length L and move burst k by δ_k, max δ − min δ ≤ L. Then I = Σc_kF(·−δ_k) has TV(I) = 2Σc_k = TV(truth). (2-D, L1 gradient, F = 1_R) For a horizontal line at height y let J_k(y) be the section of R + δ_k.
If for every y the non-empty J_k(y) are intervals with a common point, and likewise for vertical lines, then ∫|∂_xI|+|∂_yI| equals its value at the truth. For an a×b rectangle this holds whenever the shifts span at most a horizontally and b vertically.
*Proof.* A non-negative combination of indicators of intervals sharing a point p is non-decreasing before p and non-increasing after it. So its TV is twice its value at p, which is 2Σ{c_k : J_k(y) ≠ ∅}. Integrating over y gives 2Σc_k·(length of the vertical projection of R), the value for the truth. Same for columns.
For a rectangle the active sections all have length a and shifts spanning at most a, so they intersect. ∎
Blur with a symmetric log-concave kernel keeps unimodality, so equality survives in 1-D and for rectangles as long as some point is at distance at least the kernel reach from the ends of every shifted interval.

**The contrast with an ordinary edge.** Moving-edge events form a *ridge*. Smearing a ridge of blurred width σ_tot over a distance D ≫ σ_tot lowers its peak from g(0) to about 1/D, so the reward falls by a factor of about D/(√(2π)σ_tot). Smearing an area costs nothing until D reaches the area's width.
A translation also has zero TV penalty, so **the whole MPCM loss is flat over a valley as wide as the lit area**.

**Check** (`valley.py`, 48 px squares; mean loss 1/G relative to the truth; ATS = truth minus wrong, nats):

| speed error, px/window | 5 | 10 | 20 | 30 | 45 | 70 |
|---|---|---|---|---|---|---|
| flicker squares, focus | 1.005 | 1.008 | 1.011 | 1.022 | 1.044 | 1.144 |
| edge lines, focus | 1.099 | 1.193 | 1.229 | 1.215 | 1.175 | 0.958 |
| flicker squares, variance (truth = 1) | 0.98 | 0.94 | 0.86 | 0.78 | 0.64 | 0.45 |
| flicker squares, ATS | +0.025 | +0.067 | +0.160 | +0.262 | +0.420 | +0.630 |

A 30 px error costs the focus loss 2%, a loss of 22% in variance and 0.26 nats in ATS.

**Limits.** Areas whose texture is separated (blobs) are not blind: loss ratio 1.24 at 30 px and 1.37 at 60 px (λ = 4). Patches closer than the displacement merge.

### 2.3 Theorem K6 (a herding motion strictly beats the truth in a flicker area)
**Construction.** N is a region moving with the truth. Inside it flicker has constant mean density λ per polarity (Poisson counts per burst); all other events are further away than the kernel reach. θ = θ* outside N; inside, θ is any motion that keeps events in N, for example θ* plus −A(sin kx, sin ky) switched off smoothly near ∂N.
ρ̄_r is the warped density per unit λ, and T_r = mean over N of |D_x k*ρ̄_r| + |D_y k*ρ̄_r|.
**Statement.**

    E G(θ) − E G(θ*) ≥ (|N|/|Ω|)·( λT_r − 2√(κ m₂ᵇ(r) λ) ),

so θ has strictly larger expected focus once **λ > 4κm₂ᵇ(r)/T_r²**. For textured flicker with mean density λf, f of mean 1, the sufficient condition is √λ·(T_r(θ) − T_r(θ*)) > 2√(κm₂ᵇ). In the mean image (λ → ∞) on an even area every θ with non-constant k*ρ̄_r wins:
**there the truth is the worst motion, not the best.** *Proof.* Poisson counts at burst times are a Poisson process with time measure Σb_kδ_{t_k}; apply N1 and N3 with it. For texture, E|X| ≤ |EX| + sd(X) at the truth and E|X| ≥ |EX| at θ. In the limit the truth's interior gradient is 0. ∎

**Size of the headroom.** Per event the reward is at most C₁. An area with smooth pattern f earns 8⟨|∂_xf|+|∂_yf|⟩ (Sobel's gain is 8), so the headroom is at most C₁/(8⟨‖∇f‖₁⟩) = 1.45/⟨‖∇f‖₁⟩, *proportional to the texture scale* and unbounded for an even area. For edges it is at most 2σ_tot/σ (B2).
Example: contrast 0.35 and texture scale 8 px give about 29. This is a ceiling, reached only by isolated points, not what a smooth flow achieves; and at finite λ shot noise lowers it, because random texture is already rewarded (G ≈ 1.6√(κm₂λ)).

**With the TV term.** The full loss prefers θ iff ΔG > γΔV·G(θ)G(θ*) (★ of the noise note). Gentle herding is therefore blocked and stronger herding is not.

**Check** (`cross.py`, even area, integer pixels, Poisson counts in bursts; loss ratio wrong/truth, then full-loss difference with TV):

| λ | gentle (ℓ=64, kA=.5) | ℓ=64, kA=2 (20 px) | ℓ=32, kA=4 (20 px) |
|---|---|---|---|
| 0.25 | 1.000, +.003 | 0.985, −.008 | 0.984, −.010 |
| 1 | 0.994, −.000 | 0.941, −.026 | 0.942, −.026 |
| 5 | 0.972, −.005 | 0.776, −.053 | 0.785, −.051 |
| 10 | 0.962, −.004 | 0.682, −.053 | 0.678, −.054 |
| 30 | 0.883, −.010 | 0.487, −.048 | 0.480, −.050 |

The proved threshold is loose, as in N1: the preference already appears well below it.

### 2.4 Bursts are almost a continuum (why the rhythm does not matter)
In 1-D, without folding or table, ρ̄_r = Σ_k b_k φ(t_k), φ(t) = w_r(t)(1+tc')/(1+rc'). For equal bursts, one in each of n equal cells of the window, |Σφ(t_k)/n − ∫φ| ≤ TV(φ)/n. *Proof.* On each cell the point value and the mean differ by at most the variation there. ∎
So ten bursts herd like steady events of the same density. The coded loss blurs the difference further, because it moves all events of a 6.7 ms bin together.

**Check** (`cands.py`: four patterns, two densities, six wrong motions; times in bursts / uniform within their own period / shuffled over the window). Example, texture, λ = 4, ℓ=64, kA=2: 0.828 / 0.830 / 0.828. ATS: +0.149 / +0.152 / +0.151. No herding ratio in the table changed by more than about 0.02 (0.03 for one gentle case).

**Consequence.** The focus *loss* is fooled by dense area-filling events. Uniform noise of the same density fills areas too, and herding gains the same there. The theory therefore does **not** explain why added uniform noise was harmless in N2. What it does separate is areas from edges.
Flicker matters in this account because it is what fills whole surfaces with 3 to 5 or more events per pixel and polarity.

### 2.5 Does descent actually go there? (`opt.py`)
150 Adam steps on the real losses (random t_ref, TV on), 16 px control grid, edges plus patches with λ = 5 (Poisson), one scene, one seed. Final mean error in px, from the truth / from an 8 px error:

| scene | focus | ATS |
|---|---|---|
| edges only | 3.5 / 5.1 | 1.4 / 1.2 |
| edges + 100 Hz flicker | **13.3 / 17.4** | 0.5 / 0.5 |
| same events, 100 Hz removed | **13.8 / 12.9** | 0.4 / 0.5 |
| edges + uniform noise, same λ | 14.0 / 15.5 | **10.3 / 7.0** |

* The focus loss is misled as much by uniform noise and by de-rhythmed flicker as by flicker, as 2.4 predicts.
* **ATS also drifts badly in uniform noise** (its score there is flat: truth minus end = −0.001 nats). N4 says no fixed motion is *rewarded*; it does not stop an optimiser from fitting sampling noise where there is no signal. In flicker it holds because the lit
  patches have a scene-attached layout that carries motion information. An evenly lit surface filling the frame would behave like the noise row.

Started *at the truth*, the focus loss leaves it and reaches a lower loss (−0.035). A per-window optimiser with a coarse grid is not a network, so this shows the pull of the loss, not the DSEC failure itself.

### 2.6 Is there a theorem that flicker, *because it is flicker*, defeats the focus loss?
**No.** K4 rules out the stroboscopic route, 2.4 the rhythm, section 6 the regularity. What is proved is weaker: *dense events filling an area* make the truth non-optimal (K6) and wrong translations almost free (K5). Flicker is one way to get such events.

---

## 3. Variance-type contrast maximisation
**Theorem K9.** (i) Rigid wrong motion: ‖Σc_kτ_{δ_k}F‖₂ ≤ Σc_k‖F‖₂, strict unless all shifts with c_k > 0 coincide (F ≠ 0, integrable). So variance has **no free valley**.
(ii) Herding: with ρ̄_r as above, expected contrast on N rises by exactly λ²Var(k*ρ̄_r) over the truth on an even area, at every λ > 0; the crossing density is zero.
*Proof.* (i) Equality in the L2 triangle inequality needs proportional terms of equal norm, hence equal translates, and an integrable F ≠ 0 has no period. (ii) N6 with the burst time measure. ∎
**Check.** Even area, λ = 4, ℓ=64, kA=2: variance ×5.65, focus loss ×0.80. Texture: ×1.66 against ×0.83. Separated blobs: ×0.92, i.e. variance prefers the truth there while the focus loss does not (0.92).
**Plain sentence.** Variance resists wrong translations of a lit area, which the focus loss does not, but it is paid more for herding. Neither loss is safe, and the paper must not say that only MPCM is affected.

---

## 4. A decisive intervention on real windows (no training)

### 4.1 Matched time jitter
On the failing windows of 09_a/10_a/10_b move only event *times*, leaving positions, counts and polarities untouched. P = 10 ms.
* **J0 (kills flicker):** t' = t + U, U uniform on [−P/2, P/2].
* **J1 (keeps flicker, the control):** t' = t + P·M, M = ±1 with probability 1/24 each, else 0.

**Lemma K10.** Both jitters have mean 0 and variance P²/12. J0 maps every P-periodic rate to a constant, removing 100 Hz and all its harmonics; J1 leaves every P-periodic rate unchanged. (Away from the window ends; put stray events back by whole periods.)
*Proof.* Convolving with a uniform law of width P averages over one period; shifting by multiples of P does nothing. Variances: P²/12 and P²·(1/12). ∎

So any difference between J0 and J1 is due to the periodic timing, not to extra blur (the blur is |v|·2.9 ms rms in both, about 0.9 px at 30 px/window). Use the measured lamp period, and check that the 100 Hz index falls under J0 and stays under J1. In a dry run it went 0.41 → 0.04 (J0) and 0.44 (J1).

Two read-outs:
1. **Network** (inference only): EPE of the official network on raw, J0 and J1. If timing fools the *network*, EPE recovers under J0 but not under J1.
2. **Loss** (fixed flows): MPCM's preference for the official flow over official+GT, as in M1. **Theory: the same under raw, J0 and J1.** Dry run, herding against truth: 0.912 / 0.912 / 0.911.

Suggested rule, to be frozen before running: "recovers" = tile EPE at least halved under J0 *and* J0 below J1 by at least 30% in 9 of 12 windows; "same loss preference" = relative margin within ±20% of raw in 9 of 12.

### 4.2 Injection into clean windows
In clean validation windows, choose tiles and add flicker made from the window's own camera image (pattern from local brightness), moved with the ground truth, λ = 4 per polarity. Four arms with equal counts per tile: (a) 100 Hz bursts, (b) same events, times uniform within their period, (c) uniform Poisson noise,
(d) same events squeezed onto image edges. Predicted for the *loss*: (a) = (b); both flip preference to a herding or translated flow; (d) does not. This shows sufficiency; 4.1 shows necessity. The herding flow must be built on the same window, avoiding the transplant flaw of N1d.

### 4.3 What could refute the theory
* **R1.** MPCM's preference for the wrong flow disappears under J0 but not under J1: 2.4 is wrong and timing matters to the loss.
* **R2.** On failing windows the focus gain of the wrong flow comes from edge pixels and not from pixels inside area-filled flicker tiles.
* **R3.** (K5) Shift the flow of a flicker tile rigidly by 10 to 30 px/window. Predicted: MPCM focus changes far less, relative to edge tiles of equal event count, than variance and ATS do. Refuted if it changes as much.
* **R4.** (K2) ATS's preference margin should be the same for raw, J0 and J1. Refuted if J0 changes its sign in more than a few windows.
* **R5.** (K3) Shorten the window to 10 to 20 ms: ATS should become sensitive to flicker phase. If it does not, K2 is not what protects it.
* **R6.** If the official network recovers under J0 while the loss preference stays, the failure is one of **generalisation**: a network trained on daylight reads 100 Hz voxel patterns as motion. The paper would then have to separate "the loss is wrong there" from "the network fails there".

Weak alternatives: thinning (C1 already shows no cure) and pair cancellation. In the dry run, deleting ON/OFF pairs at a pixel moved the herding ratio from 0.912 to 0.969, but random deletion of the same number gave 0.952. That is too close to be decisive.

---

## 5. How this fits the existing results
| observation | theory |
|---|---|
| M1: focus prefers the wrong flow in 16/20 | allowed by K6 at the measured densities |
| N1b: gain 7.7, 5.1, 3.2, 1.4% at 100, 50, 25, 10% events | grows with density as K6 says; no fit was attempted |
| N1c: shuffled times keep 84% of the gain | **predicted by 2.4**, and evidence *against* a timing-based account of the loss |
| N2: uniform noise harms the networks little | **not explained** by the loss theory |
| FL1: failure follows the 100 Hz index at fixed density | **not explained** by the loss theory alone: at equal density and layout the loss does not react to 100 Hz. Either flicker tiles differ in layout (more area, less edge) or the network reacts to timing. 4.1 decides |
| Taming CMax reports 3.36 px on 10_a, 3.22 after EFR (Skullerud) | flicker is not fatal to every CMax-type method; de-flickering changed little |

---

## 6. Assumption check on real tiles (`real_stats.py`; exploratory, no flow or loss evaluated)
6 windows per sequence, 16×16 tiles with more than 1 event/px/polarity. "Flicker" = more than half of the spectral power at 100 Hz.

| | λ (median) | local Fano factor (1 = Poisson) | empty pixels | events in the best half of the 10 ms cycle, per polarity |
|---|---|---|---|---|
| 09_a flicker / other | 3.8 / 1.7 | 0.95 / 0.57 | 9% / 33% | 97% / 63% |
| 10_a flicker / other | 2.9 / 2.1 | 0.96 / 0.55 | 13% / 25% | 93% / 57% |
| 10_b flicker / other | 4.8 / 2.8 | 1.03 / 0.60 | 5% / 25% | 96% / 65% |
| val 05_b, 11_c (none flicker) | 3.3, 3.0 | 0.77, 0.74 | 15%, 17% | 52%, 53% |

* **Supported:** alternating bursts, and area filling (few empty pixels).
* **Refuted: regularity (K8).** If each pixel fired like clockwork, herding would gain far more (loss ratio 0.43 instead of 0.68 at λ = 10, integer pixels). But flicker tiles are close to Poisson, and *less* regular than the others. Use the Poisson column.
* **Density alone does not separate:** the validation tiles are almost as dense. This again leaves layout or network response as the discriminating factor.
* The Fano factor uses differences of neighbouring pixels, so fine texture raises it.

---

## 7. Prior art to cite
Pages checked on the web through summaries; read each before citing.
* **MotionPriorCMax** (Hamann et al., ECCV 2024, arXiv 2407.10802). States that contrast maximisation rests on brightness constancy, "violated here by flickering street lights", for night sequence zurich_city_14, and lists flicker as a limitation. **The observation is therefore already published by the baseline's authors.** Ours to claim: the measurement (100 Hz index, controls), the mechanism and the comparison.
* **Taming Contrast Maximization** (Paredes-Vallés et al., ICCV 2023, arXiv 2303.05214). Removes night sequences, including 09_* and 10_*, from training because flashing artificial lights break constant illumination.
* **Skullerud, TU Delft BSc thesis 2024**, "Improving Optical Flow Estimation Accuracy Using Space-Aware De-Flickering". States that CM-based methods drop sharply on DSEC night sequences because of the 50 Hz grid; tests Taming CMax and E-RAFT on 10_a and 02_d; de-flickering hardly helps. Closest prior work on the empirical question; must be cited.
* **Wang et al., ICRA 2022**, "A Linear Comb Filter for Event Flicker Removal" (EFR, arXiv 2205.08090). Per-pixel comb filter; a filtered baseline a reviewer will ask for.
* **Prophesee anti-flicker (AFK)** hardware block and SDK version; bias tuning against flicker (arXiv 2511.02180).
* **E-VLC** (Shiba et al., CVPRW 2025, arXiv 2504.18521): contrast maximisation with flickering LEDs still helps to estimate motion. Consistent with K4; a counter-example to any claim that flicker always breaks it.
* **Density Invariant Contrast Maximization** (Arja et al., arXiv 2304.14125): false contrast maxima under dense noise.
* **EE3P / EEPPR** (arXiv 2402.14958, 2408.06899): measuring periodic event sources; relevant to our index.
* **Pixel physics:** v2e (arXiv 2006.07722), Graca et al. (arXiv 2304.04706).
* [CHECK] Total variation keeping its value under monotone blur is standard (coarea formula; Rudin-Osher-Fatemi literature). Averaging of fast oscillation by integration by parts is standard. Neither is a claim.
* We found no paper that analyses flicker *inside* a contrast objective or states a robustness result for a flow loss under flicker. The search was short, so write "to our knowledge".

---

## 8. Weakest steps, in the order a reviewer would attack
1. **The loss theory does not single out flicker.** It says "dense areas". FL1 shows an effect of 100 Hz at fixed density. Until 4.1 is run, "flicker makes the focus loss fail" is an association plus a mechanism that does not use the flicker.
2. **Loss optimum or network generalisation.** K5 and K6 concern the loss. The network at test time does not minimise any loss.
3. **K6's threshold is loose**, and herding is blocked by TV at small amplitude. That real wrong flows are herding flows is suggested by N1a (RMS divergence 14 against 1.1), not proved.
4. **K2 needs fixed θ, scene-attached patterns and many cycles**, and leaves TV_t[G] as a scene quantity. Its constant is loose.
5. **The coded score differs from K1/K2:** kernel cut at 3h, anchor-side visibility, `anchor_margin`.
6. **K5 is exact only for areas with even brightness.** Texture restores a cost.
7. **Robustness is not accuracy.** M1 found ATS preferring our network to our network plus GT in 19/20 windows.

**Safe sentence for the paper.** "For scene-attached flicker with n cycles per window, the anchored score's optimum moves by O(1/n) under standard curvature conditions, while the gradient focus is flat under translations of a lit area and, above a density threshold, strictly prefers motions that break the area into ridges."
