# Noise herding: does dense noise make the gradient focus prefer wrong motion?

Companion to `paper_theory.md` (its notation, Theorems A, B2, C, E, F3 are used). Scripts and logs:
`/tmp/claude-1002/s/255081638430/scratchpad/theory2/` (`consts.py`, `longwave.py`, `lwcheck.py`, `mc_noise.py`, `lutcomb.py`, `mc_sig.py`,
`mc_ats.py`, `extra.py`, `dens.py`; the scratch folder is not durable). Simulations are synthetic checks of formulas, not evidence about DSEC.

| Claim | Status |
|---|---|
| N1. Focus reward of a herding motion on Poisson noise grows like √λ relative to the truth, without bound | **proved**, all λ, for the real IWE and Sobel; the proved crossing density is loose (11 to 38 events/px/polarity in the examples) |
| N2. Sharp crossing density for smooth warps, λ_c ∝ (wavelength)² | **proved only as a limit** (λ → ∞, wavelength² ∝ λ, no folding); checked at kA = 0.5; **overstates the gain by about 2x at kA = 0.9** |
| N3. An edge signal does not protect against N1; it only makes the TV term count for more | **proved** for motions equal to the truth near edges |
| N4. ATS, homogeneous noise: no motion has a higher expected score than a density-preserving one, at **any** sample size | **proved**, exact, torus, fixed motion |
| N5. ATS, signal plus noise: the truth is optimal up to an explicit finite-λ term | **proved** under stationarity (S) |
| N6. Variance: herding is rewarded at **every** noise density, gain linear in λ | **proved** |
| "Incoherent means the truth is safe at low density" | true only for smooth warps. The coded 4-px look-up table lowers the crossing to below about 0.25 |
| "This explains the DSEC failures" | **not shown**. Fixed-pattern noise reverses part of the effect, flicker is a rival cause, and one other sequence has similar density |

---

## 1. Model and the focus loss

**Events.** Per polarity and per window, noise is a homogeneous Poisson process on Ω × [0,1] with density λ (events/px/polarity/window), independent of
the signal events, which lie on moving edges. Positions are continuous (DSEC events are rectified, so they are not integers).

**Loss.** With r = t_ref, w_r(t) = 1−|t−r|. Each polarity image is I(z) = Σ_i w_r(t_i) k(z − x'_i), with x'_i the warped position and k the bilinear vote followed by the 3-tap blur.
G = mean over pixels and polarities of |D_x I| + |D_y I|, D the Sobel operator. Loss = E_r[1/G] + γV, γ = 0.003, V the Charbonnier TV.

**Constants, measured from the actual code.** κ = ∫(D_x k)² = **1.815**, C₁ = ∫|D_x k|+|D_y k| = **11.61**, K₂ = ∫k² = **0.1016**.
Sobel answers a slope g with 8g. Integrals of the time weight (checked by quadrature):

    m₀(r) = ∫w = ½ + r(1−r),    m₂(r) = ∫w² = (1+3r(1−r))/3,
    q(r) = ∫w(r−t)dt = (2r−1)(1+2r−2r²)/6,    q₂(r) = ∫w²(r−t)dt = f(r)−f(1−r),  f(u) = u²/2 − 2u³/3 + u⁴/4.

**Motions.** Official DSEC prior: straight trajectories x(t) = p + t·c(p). Displacement amplitude A px/window, wavelength ℓ = 2π/k.
The running example is c = −A(sin kx, sin ky), whose dimensionless strength is **kA = 2πA/ℓ**, the peak convergence per window. Trajectories cross (fold) when kA > 1.
A common translation added to truth and candidate changes nothing in the continuous model.

### 1.1 How much herding is achievable at a given reference time
**Lemma 1 (exact, straight trajectories, no folding).** In one dimension the expected warped weight per unit noise density, at y = p + r c(p), is

    ρ̄_r(y) = m₀ − q(r) · c'(p) / (1 + r c'(p)),        and with weights w²:   σ̄²_r(y) = m₂ − q₂(r) · c'(p) / (1 + r c'(p)).

*Proof.* Noise is uniform in x at each t. Along the family x = p + t c(p), y = p + r c(p), dx/dy = (1+t c')/(1+r c'). Multiply by w (or w²), integrate over t. ∎

* **At r = ½ a straight-line 1-D motion herds nothing**, because q(½) = 0: early events pile up exactly where late ones thin out. |q| is largest, 1/6, at r = 0 and 1.
* In 2-D the Jacobian is 1 + t div c + t² det Dc, and at r = ½ what remains is Var_w(t)·m₀·det(Dc)/(1+½ div c+¼ det Dc), second order in c.
* So a random reference reduces herding but does not remove it. (Zoom collapse, by contrast, is defeated by random reference: Theorem B2 iv.)
* Folding motions and the look-up table are not covered by Lemma 1. Both herd at every r (section 1.4).

### 1.2 Theorem N1 (crossing exists; every λ)
Let θ* keep the noise uniform (translation, or any density-preserving motion), and let θ be **any** fixed motion, folded or not, look-up table included. Define
T_r(θ) = mean over pixels of |D_x k*ρ̄_r| + |D_y k*ρ̄_r|. Without border loss,

    E G(θ*) ≤ 2 √(κ m₂(r) λ),        E G(θ) ≥ λ T_r(θ),        E G(θ)/E G(θ*) ≥ √λ · T_r(θ) / (2√(κ m₂)).

So θ has higher expected focus at reference r whenever **λ > λ\*_r = 4κm₂(r)/T_r(θ)²**. Also E G ≤ λ m₀ C₁ always, so the advantage grows exactly like √λ.

*Proof.* Under θ* each D_c I(z) has mean 0 (∫D k = 0) and, by Campbell's formula, variance λκm₂. Cauchy–Schwarz gives E|D_c I| ≤ √(λκm₂).
Under θ, E|D_c I| ≥ |E D_c I| = λ|D_c k*ρ̄_r|. Average over pixels. The last bound is the triangle inequality. ∎

**From E G to the loss.** Adding one event changes G by at most C₁/(2|Ω|), so the Poisson–Poincaré inequality gives Var G ≤ λC₁²/(2|Ω|): at λ = 4 on 640×480 the
standard deviation is at most 0.03, against G ≈ 3. Hence E[1/G] ≈ 1/E G. At image scale the comparison of losses is the comparison of the E G.

**Is it unbounded in practice?** The relative reward is, but the absolute one is not: 1/G itself falls like λ^{-1/2}. That matters once TV is included (N3).

### 1.3 Theorem N2 (sharp crossing in the smooth, long-wave limit)
Let c(p) = C(kp)/k with C fixed and smooth, no folding, no look-up table. Let λ → ∞ and k → 0 with **s = λk²** fixed. Then

    E G / √λ  →  mean over position of  Σ_{c=x,y} F( 8√s ∂_c ρ̄_r , √(κ σ̄²_r) ),
    F(μ,σ) = E|μ+σZ| = σ√(2/π) e^{−μ²/2σ²} + μ erf(μ/(σ√2)),

while the truth gives 2√(2κm₂/π). *Proof.* The kernel covers a bounded area in which the intensity becomes constant. The mean is λD k*ρ̄ = 8λk∂ρ̄ + O(λk³),
because D is odd; divided by √λ it tends to 8√s∂ρ̄. The variance over λ tends to κσ̄². The Lindeberg condition holds as λ → ∞, and second moments are bounded, so E|·| converges. ∎

**Small-amplitude reading.** To second order in c the relative change of G at reference r is

    ΔG/G = 16 λ q² ⟨|∇ div c|²⟩ / (κ m₂)  −  q₂² ⟨(div c)²⟩ / (8 m₂²).

First term: coherent mean gradient. Second: concavity of √ — uneven noise has *less* average incoherent gradient. **So the hypothesis is false below a crossing density:** there,
smooth herding is mildly penalised. Averaging over a random reference,

    λ_c = 0.0084 · ⟨(div c)²⟩/⟨|∇div c|²⟩ = 0.0084/k² = 2.1e-4 · ℓ²    (events/px/polarity/window),

independent of amplitude to this order: 0.9 at ℓ = 64 px, 2.0 at 96, 3.5 at 128. At finite amplitude, from the full formula, it falls to 0.58 at ℓ = 64 and 1.3 at ℓ = 96 for kA = 0.5 (1-D sinusoid).

### 1.4 What the coded look-up table adds: a 4-px comb
The loss moves each 4×4 cell rigidly, in 15 time bins. A flow with divergence e therefore opens gaps and overlaps at cell borders: to first order, instead of density −a·e (a = r−t),
the warped noise gets lines of weight −4a·e every 4 px. This is coherent at a wavelength of 4 px whatever the smoothness of the flow. It averages out only where the cell displacement sweeps
several pixels between time bins. Gaussian-field prediction (N2's F evaluated with the actual warp) of the loss ratio wrong/zero, for λ = 0.25, 1, 4, 16, 64:

| flow | exact smooth warp | table with 1-px cells | **coded 4-px cells** |
|---|---|---|---|
| ℓ=64, kA=0.5 | 1.000 0.999 0.996 0.981 0.932 | 1.000 0.999 0.995 0.980 0.926 | **0.997 0.988 0.954 0.851 0.638** |
| ℓ=96, kA=0.5 | 1.001 1.001 0.999 0.993 0.968 | 1.001 1.000 0.995 0.979 0.923 | **0.999 0.992 0.966 0.885 0.706** |
| ℓ=96, kA=0.9 | 1.002 0.996 0.976 0.932 0.840 | 1.003 0.999 0.986 0.940 0.816 | **0.999 0.986 0.941 0.820 0.607** |

For gentle flows most of the measured gain is this artefact, not the smooth herding of the hypothesis. The first-order description of the comb is a derivation, not a theorem; the table is numerical.
The comb also rewards the divergence of a *true* zoom.

### 1.5 Theorem N3 (signal strength and TV)
Let N ⊂ Ω be a region, moving with the truth, further than the kernel reach from every edge event, and let θ = θ* outside N, moving events of N only within N. Then the
signal contributes identically to both motions and

    E G(θ) − E G(θ*) = (|N|/|Ω|) · [noise-only difference on N]  ≥  (|N|/|Ω|) ( λT_r − 2√(κm₂λ) ).

*Proof.* Pixels outside N see identical images; pixels in N see only noise. Apply N1 on N. ∎

**The crossing density of the focus term does not depend on signal strength.** The hoped-for protection by the bounded headroom of clean edges (B2) does not exist, because the wrong motion can leave the edges alone.
Signal enters only through TV. The full loss prefers θ iff (up to the averaging over r)

    ΔG  >  γ ΔV · G(θ*) G(θ),      G(θ*) ≤ S + 2√(κm₂λ),  S = signal focus,                                  (★)

* For the sinusoid, V is close to 16·(2/π)·kA·E|t−r| = 3.40·kA when the table resolves the wave, i.e. γV ≈ 0.0102·kA (32-neighbour averaging multiplies the wave by about
  2J₁(12.8k)/(12.8k), 0.8 at ℓ = 64). Simulated: 0.0043 at ℓ = 64, kA = 0.5.
* TV is linear in amplitude and the gain is quadratic, so **TV creates an amplitude barrier**: small herding never pays. Substituting ΔG = Γ(kA)²G, the condition is kA > 0.0102·G/Γ.
* If θ is pure noise herding, G(θ) ≈ λT for large λ, so (★) becomes 1/(S+1.6√(κm₂λ)) − 1/(S+λT) > γΔV. This fails again at **very high** density or signal, where both focus terms vanish: λ above
  roughly (1/(1.6√(κm₂)γΔV))², in the thousands or more. With G ≈ 3 at λ = 4, 1/G = 0.33 against γV of 0.005 to 0.026, so TV is weak in the DSEC range.

**Explicit conservative threshold, focus term with a global (not edge-avoiding) motion.** Using |a+b| ≥ |a|−|b| and S_max = m₀C₁ρ_s (ρ_s = signal events/px/polarity):
wrong wins if λT − 2√(κm₂λ) > S_max + S, i.e. √λ > [√(κm₂) + √(κm₂ + T(S+S_max))]/T. This threshold does grow with signal; N3 shows a smarter wrong motion avoids it.

### 1.6 Simulation with the real loss code (192×192, 5 reference times, interior pixels)

Noise only, against zero motion. "Gauss" is F with the actual warp, no fitted constant.

| ℓ, kA (A px) | λ | loss ratio, simulated | Gauss | full loss incl. TV, wrong − zero |
|---|---|---|---|---|
| 64, 0.5 (5) | 0.25 / 1 / 4 / 16 / 64 | 0.996 / 0.987 / 0.957 / 0.856 / 0.643 | 0.997 / 0.988 / 0.954 / 0.851 / 0.638 | −.002 / −.005 / −.011 / −.020 / −.026 |
| 64, 2 (20) | same | 0.988 / 0.942 / 0.826 / 0.617 / 0.384 | 0.985 / 0.940 / 0.825 / 0.615 / 0.378 | −.003 / −.026 / −.045 / −.051 / −.038 |
| 32, 4 (20) | same | 0.974 / 0.928 / 0.790 / 0.558 / 0.324 | 0.978 / 0.926 / 0.788 / 0.554 / 0.322 | −.023 / −.037 / −.059 / −.062 / −.044 |
| 96, 0.9 (14) | same | 0.998 / 0.989 / 0.943 / 0.823 / 0.612 | 0.999 / 0.986 / 0.941 / 0.820 / 0.607 | **+.006 / +.002** / −.010 / −.021 / −.024 |
| 96, 2 (31) | same | 1.000 / 0.964 / 0.870 / 0.680 / 0.435 | 0.997 / 0.963 / 0.869 / 0.678 / 0.436 | **+.018** / −.007 / −.027 / −.037 / −.031 |

Over all 60 cells the ratio was within about 0.011 of Gauss, and √λ growth of G at zero motion held to 3% (λ = 0.25) or better. N1's guaranteed crossing λ\* (averaged over r) was 11 to 38, far above the real one.
In units of the baseline, the wrong motion's advantage at DSEC-like λ = 2 to 4 is about 5 to 20% of 1/G, not a multiple.

Analytic 1-D flow without tiles or table (ℓ = 96), against N2 itself: kA = 0.5, λ = 0.25, 1, 4, 16: 1.0007, 1.0013, 0.9986, 0.9950 (se 0.0006 to 0.0018) against 1.0003, 1.0001, 0.9991, 0.9954. Good.
kA = 0.9: 1.004, 0.999, 0.990, 0.967 against 0.997, 0.987, 0.965, 0.923. **N2 fails here**: near folding the ridges are narrower than the kernel, so "intensity constant over the kernel" is false.

Edges plus noise; truth translates by (10, 4) px. "Local" herding equals the truth within 14 px of edges. ρ = events per px of edge/polarity.

| ρ | λ | herd everywhere (ℓ48, kA2): ratio | local: ratio | local, full loss diff | ATS truth − local, h=1 (>0: truth wins) |
|---|---|---|---|---|---|
| 3 | 0 | 1.017 | 1.000 | +.0063 | 0 |
| 3 | 0.25 | 0.992 | 0.996 | +.0010 | +.040 |
| 3 | 1 | 0.952 | 0.988 | −.0026 | +.044 |
| 3 | 4 | 0.859 | 0.965 | −.0067 | +.044 |
| 3 | 16 | 0.665 | 0.891 | −.0135 | +.046 |
| 10 | 0.25 | 1.001 | 1.000 | +.0047 | +.029 |
| 10 | 1 | 0.968 | 0.993 | **+.0016** | +.037 |
| 10 | 4 | 0.863 | 0.967 | −.0046 | +.046 |
| 10 | 16 | 0.676 | 0.896 | −.0116 | +.048 |

As (★) says: with TV the crossing moves from λ between 0.25 and 1 to between 1 and 4 when the signal is 3.3 times stronger. The focus-only ratio falls below 1 by λ = 0.25 (ρ = 3) and between 0.25 and 1 (ρ = 10); the gain is so small there
that the transition ring around the edges, which N3 excludes, still matters.

### 1.7 Cases where the prediction fails (λ = 4, noise only, loss ratio to **zero motion**)

| noise | true-like translation (10,4) | herd ℓ64 kA0.9 | herd ℓ64 kA2 | ATS: zero − translation |
|---|---|---|---|---|
| Poisson, continuous positions | 1.001 | 0.906 | 0.809 | +.0015 |
| Poisson, integer pixels | 1.146 | **1.015** | 0.901 | −.0007 |
| regular (refractory-like), integer pixels | 1.114 | 0.914 | 0.773 | −.0003 |
| fixed-pattern rates, variance ν²=0.05 | 1.201 | **1.072** | 0.968 | +.0031 |
| fixed pattern, ν²=0.3 | 1.483 | **1.268** | **1.191** | +.0074 |
| fixed pattern, ν²=1 | 1.811 | **1.472** | **1.484** | +.0260 |

* Integer pixels: raw events skip the bilinear blur, so κ is 2.379 instead of 1.815. Any motion then costs a factor up to √(2.379/1.815) = 1.145.
* **Fixed-pattern noise** (pixels with different noise rates) is itself coherent at zero motion, with gradient growing like λν. It makes *zero motion* attractive and beats herding at ν² ≳ 0.05 to 0.3.
  It also hurts the *true* motion, by more than it hurts herding: herding still beats the translating truth in every row. So noise misleads the focus by two routes, and which wrong motion wins depends on ν².
* ATS shares the zero-motion preference under fixed-pattern noise (last column), at a much smaller size. It is not immune: Theorem E's stationarity is violated.

### 1.8 Are the failing sequences in the range? (5 windows per sequence, raw pixels, `dens.py`; no loss was evaluated)

| sequence | λ mean | block median | block 90% | share of noise-like 16×16 blocks | λ in those | ν² (half-window split) in those |
|---|---|---|---|---|---|---|
| zurich_city_09_a (failing) | 2.8 | 1.2 | 6.7 | 33% | 1.9 | 0.08 |
| zurich_city_10_b (failing) | 3.9 | 2.0 | 10.0 | 24% | 3.9 | 0.06 |
| zurich_city_01_a (official network good) | 1.5 | 0.8 | 3.9 | 28% | 2.2 | 0.05 |
| zurich_city_02_a | 2.6 | 1.8 | 4.9 | 26% | 2.8 | 0.04 |
| thun_00_a | 1.5 | 0.1 | 4.8 | 9% | 3.0 | 0.01 |

"Noise-like" = count variance/mean < 1.5 and more than 0.5 events/px (both polarities). This is a crude criterion, and weak texture can satisfy it. ν² here includes real structure, so it is an upper-type estimate.
The densities are above the simulated crossing. **But 02_a is just as dense, and only 24 to 33% of blocks look Poisson. Density alone does not separate the failing sequences.**

---

## 2. ATS under the same model

### 2.1 Theorem N4 (noise gives no reward for any motion, at any sample size)
**Assumptions.** Pure homogeneous noise on a torus. N ≥ 3 events, independent, uniform in space, times independent of position. The motion θ is any fixed family of maps: folding, crossing, or a free velocity per event
are all allowed, and no cocycle property is needed. Kernel K ≥ 0 arbitrary (truncated or not), any h > 0, any floor ε > 0, a lag window counted by W_i as in the code, no visibility factor. Then

    E S_N(θ) ≤ E S_N(θ_unif),

θ_unif being any motion that keeps the transported sources uniform (zero, translation, the truth if it is locally area-preserving).

*Proof.* Condition on anchor i, its time t and the number n of sources in its window. Given this, the transported sources Y₁..Y_n are i.i.d. with some density ρ (a mixture over source times), independent of the
smoothed anchor x̃, which is uniform. With b = nε and Frullani's formula log u = ∫₀^∞ (e^{−v} − e^{−vu})/v dv,

    F_x̃[ρ] := E log( b + Σ_j K(x̃−Y_j) ) = ∫₀^∞ [ e^{−v} − e^{−vb} (1 − ⟨ρ, g_v⟩)^n ] dv/v,    g_v(y) = 1 − e^{−vK(x̃−y)} ∈ [0,1).

z ↦ −(1−z)^n is concave on [0,1] and z = ⟨ρ,g_v⟩ is linear in ρ, so **F is concave in ρ**. Moving the anchor is the same as shifting ρ: F_x̃[ρ] = F_0[τ_x̃ρ]. Averaging over the uniform anchor and
using Jensen, avg_x̃ F_0[τ_x̃ρ] ≤ F_0[avg_x̃ τ_x̃ρ] = F_0[uniform]. Average over t and n. ∎

* This is stronger than "in expectation up to finite-sample terms". **The contraction bias of Theorem A.4 does not occur for uniform noise**: that bias needs anchors concentrated in a region, and uniform anchors stay spread out.
* The contrast with the focus is exact. Both are nonlinear functions of a Poisson sum. The focus is **convex** in the image and evaluated where the warped events go; ATS is **concave** in the transported density and
  evaluated at fixed, uniform points.
* Size of the penalty for w ≡ 1, many events, small amplitude: ½·⟨(t−½)²⟩·⟨(div c_h)²⟩ = **⟨(div c_h)²⟩/24** nats, which is (kA)²e^{−k²h²}/24 for the 2-D sinusoid. Unlike the focus gain it is independent of λ.

Simulation (`AnchoredExact`, visibility off, λ from 0.02 to 8, 10 flow/bandwidth settings, 50 cells): 49 cells positive. The exception is −0.009 ± 0.017 at λ = 0.02.
For ℓ = 64 at λ = 8: 0.0038 against 0.0037 (kA .3, h 1), 0.0187 against 0.0202 (.7, 1), 0.0182 against 0.0187 (.7, 3). The small-amplitude size formula is wrong for folding flows
(ℓ = 32, kA = 4: 0.12 against 0.64); the sign still holds, as proved.

### 2.2 Theorem N5 (signal plus noise, finite density)
Assume (S) for the mixture of signal and noise under θ*, matched full kernels, w ≡ 1, no visibility factor. With B = log(1+1/(2πh²ε)) and n_e(x,t) = (Σ_j E K_j)²/Σ_j E K_j² the effective number of neighbours at the truth,

    E S_N(θ) ≤ E S_N(θ*) + D_N + log(1+δ_ε)     for every fixed θ,      D_N ≤ E[ 1/n_e + B e^{−n_e/8} ].

*Proof.* Upper side: Jensen gives E S_N(θ) ≤ S_{h,ε}(θ) ≤ S_{h,ε}(θ*) + log(1+δ_ε) (Prop. A.2). Lower side at θ*: let X be the density estimate over its mean u. Since log X ≥ (X−1) − (X−1)² for X ≥ ½,
E log X ≥ −Var X − B·P(X < ½), Var X ≤ 1/n_e, and the lower-tail Bernstein bound for non-negative summands gives P(X<½) ≤ e^{−n_e/8}. The floor only helps. ∎

* In noise of density Λ = 2λ (ATS pools polarities) n_e = 4πh²Λ. At λ = 3, h = 1, n_e = 75 and D_N ≤ 0.015 nats. The leading-order size is half of 1/n_e, i.e. 1/(8πh²Λ): simulated −0.0112 to −0.0121 against −0.0099 at λ = 2, and
  −0.040 to −0.045 against −0.040 at λ = 0.5.
* So noise shrinks the finite-sample defect: **more noise makes ATS closer to proper and the focus further from it.** With D_N + floor ≈ 0.025, any motion whose population KL exceeds 0.025 nats loses in expectation. On pure noise that is about kA > 0.8.
* **Condition that can fail:** (S) needs noise to stay uniform under the true motion. If the truth has divergence d(x), transported noise is not uniform and the truth itself loses up to about β⟨d²⟩/24 nats (β = noise share) to a motion
  that is locally area-preserving. For driving scenes with d ≈ 0.1 to 0.3 that is ≤ 0.004 nats. Small, but it does push towards less divergence.
* **What noise costs ATS is power, not sign.** The signal is diluted. In section 1.6's setting, truth against zero motion went from +0.58 nats at λ = 0 to +0.006 at λ = 1 and to −0.0004 ± 0.0004 at λ = 16 (ρ = 3), i.e. undetectable.
* **Not covered:** θ chosen after seeing the events. A flexible flow can fit noise fluctuations; the usual heuristic optimism is (degrees of freedom)/(2N), about 0.005 nats for 9600 tile coefficients and 10⁶ events. The same gap exists in N1 to N3.
* Not covered either: the anchor-side visibility factor and `anchor_margin` (F.1, F.3b), which the training code uses.

---

## 3. Variance-type losses (CMax)

**Theorem N6.** For pure noise and any motion that loses no mass, with ρ̄ as above,

    E[mean I²] = λ m₂ K₂ + λ² mean( (k*ρ̄_r)² ),      so the expected contrast is   λ m₂K₂ + λ² Var_x(k*ρ̄_r)   (up to O(1/|Ω|)).

*Proof.* Campbell: Var I(z) = λ∫k²σ̄², whose spatial mean depends only on total mass; add the squared mean. ∎

* The shot-noise term is the same for every motion. So **every non-uniform herding is rewarded at every density: the crossing density is zero**, and the relative gain 1 + λVar(k*ρ̄)/(m₂K₂) is linear in λ. The same holds for the squared gradient, with κ for K₂.
* Check (ℓ = 64, kA = 2): simulated variance ratio 1.254, 1.989, 5.04, 17.0, 63.7 at λ = 0.25, 1, 4, 16, 64. (ratio − 1)/λ = 1.02, 0.99, 1.01, 1.00, 0.98: linear.
* With signal the edge-avoiding argument of N3 applies unchanged for an exactly edge-avoiding motion. In simulation the local motion's transition ring touched some signal: the ratio was 1.010 at ρ = 3, λ = 0.25, but 1.000 (tie) at ρ = 10, λ = 0.25, then 1.09 and 1.02 at λ = 1.
* **So this mechanism does not single out MPCM.** Variance is worse in theory. The L1 focus is the milder case, and the paper must not present herding as an MPCM-only defect.

---

## 4. Falsifiable predictions on real data (no new training)

Use fixed motions: official network N, N+GT, our network, zero flow. Fix all thresholds before running.

* **P1. Noise injection (the decisive causal test).** Take *clean* windows where MPCM ranks GT above the official network's flow **on a failing window** (transplant that flow, or use the herding flow of section 1). Add uniform Poisson events at λ = 0.5, 1, 2, 4, 8.
  Predicted: the MPCM preference for the wrong flow rises monotonically and flips; ATS never flips. *Refuted if* there is no flip by λ = 8 for flows with rms div ≥ 0.5.
* **P2. Thinning.** On the 16/20 failing windows keep 100, 50, 25, 10, 5% of events. Predicted for noise-only regions (ℓ64, kA2): 0.83, 0.90, 0.94, 0.98, 0.99 — the advantage fades, and the ratio at (keep ½, polarities merged) equals the ratio at (keep 1, split).
  *Refuted if* the preference is unchanged or grows under thinning. Compare 1/G ratios, not the full loss, since thinning rescales 1/G against TV (D.3).
* **P3. Polarity merging** doubles λ. Predicted: stronger preference for the wrong flow (simulated 0.829 → 0.732 at λ = 4). Real edges also change when polarities merge, so check on noise-like blocks.
* **P4. Where the gain sits.** Split G's pixels into noise-like and edge blocks (warped positions; count variance/mean). Predicted: the wrong flow's advantage comes from the noise-like blocks. *Refuted if* it comes from edge blocks; then the cause is C1/C2-type edge merging or flicker.
* **P5. The wrong flow must have structure.** Herding needs divergence. Predicted: rms div of the official flow on failing windows is ≥ 0.3 per window and well above GT's, at wavelengths ≲ 100 px. *Refuted if* the bad flow is a smooth, nearly divergence-free wrong translation. **This is the cheapest test; run it first.**
* **P6. Table size.** Evaluate with `lut=1` instead of 4. Predicted: the preference shrinks clearly for gentle flows and little for folding ones.
* **P7. Reference time.** For non-folding straight flows the advantage is smallest at t_ref = ½ and largest at 0 and 1.
* **P8. Window length.** At fixed velocity, both λ and kA grow with the window, so preference should grow faster than in P2 at the same λ. A test of consistency, not decisive.
* **P9. Sequence control.** 02_a has similar density. If the noise account is right, M1 repeated there with an *equally divergent* wrong flow should also prefer the wrong flow. If it does not, something specific to 09_a/10_b is needed.
* **Rival explanation: flicker.** Night light sources create synchronous events that follow no motion. Test: replace each event's time by a random time from the same window within noise-like blocks. Poisson herding is unchanged by this; an effect of synchronous bursts disappears.
* **Zero motion.** Fixed-pattern noise predicts that MPCM ranks *zero flow* above GT on failing windows. If so, the zero-motion route of 1.7 is active as well.

**What would refute the theory rather than its relevance:** for real noise-like blocks, measured G at two motions differing by more than about 5% from the Gaussian-field formula, using only the block's λ and ν². The theorems themselves are only as good as the Poisson assumption.

---

## 5. Prior art and weakest steps

**Checked on the web (secondary summaries of the pages, read the papers before citing).**
* **Density Invariant Contrast Maximization for Neuromorphic Earth Observations, arXiv 2304.14125.** *The closest prior work; must be cited.* Models noise as a uniform slab sheared by a candidate translation, derives that the variance is non-zero at wrong speeds and scales with the square of the event
  density, and corrects it by a multiplicative factor. Its effect comes from the overlap window at the borders, for translations and the variance only. So "noise creates false contrast maxima" is **not** new. What we did not find there: smooth dense flows, the L1 gradient focus and its √λ law,
  crossing densities, random reference and the exact Lemma 1, the signal-independence of N3, and any statement for an anchored score.
* **Motion-prior Contrast Maximization, arXiv 2407.10802.** Reports its DSEC exception on the night sequence zurich_city_14 and attributes it to **flickering street lights** violating brightness constancy. That is a published rival explanation for our observation.
* **Taming Contrast Maximization, arXiv 2303.05214.** Leaves night sequences, including zurich_city_09_* and 10_*, out of training for the same reason. This supports the belief that 09/10 are night recordings.
* **Simultaneous Motion And Noise Estimation with Event Cameras, arXiv 2504.04029**, and globally optimal contrast maximisation (arXiv 2206.05127, 2002.10686): noise and the landscape; check for density statements.

**From memory, to verify.** Event collapse analyses (Shiba et al.) [CHECK]; reward-function comparison including noise (Stoffregen and Kleeman, CVPR 2019) [CHECK]; ST-PPP (Gu et al.) [CHECK]; Poisson–Poincaré inequality (Last and Penrose) [CHECK]; lower-tail Bernstein bound for non-negative variables (Maurer) [CHECK].

**Weakest steps, in the order a reviewer would attack.**
1. **Link to the failures.** We show the loss *can* prefer herding at DSEC densities. We have not shown that the MPCM networks' wrong flow *is* herding. M1 is equally consistent with flicker or edge merging. P1, P4 and P5 decide.
2. **Poisson noise.** With pixel-to-pixel rate variance ν² ≈ 0.05 to 0.3 the focus prefers zero motion to gentle herding. The rough real estimate, 0.06 to 0.08, is inside that range for integer positions.
3. **The proved threshold is loose** (11 to 38), above the measured λ of 2 to 4. The claim "above threshold on DSEC" rests on the Gaussian-field formula and simulation, not on N1.
4. **Most of the gain for gentle flows is the 4-px table artefact.** A reviewer can say this is a coding detail, fixable without abandoning the loss.
5. **Optimum, not training.** The theorems compare fixed motions. They do not say a network reaches herding, and with TV there is an amplitude barrier.
6. **N4 is on a torus** with no visibility factor and no margin, unlike the training configuration.
7. The advantage at realistic density is 5 to 20% of 1/G. That is enough to rank wrongly; whether it explains an EPE of 10 to 24 is open.

**Plain sentence.** In dense random noise, sharpness losses can always be increased by sweeping the noise into ridges, while a score evaluated at the raw events cannot be increased that way by any motion; whether this is what happened on the failing DSEC sequences still has to be tested.
