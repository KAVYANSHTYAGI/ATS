# The marked score, and what "anchored to raw measurements" does and does not guarantee

Companion to `paper_theory.md` (A, B, C, E, F), `paper_theory_noise.md` (N) and `paper_theory_flicker.md` (its K-theorems are written FK1, FK2... here, to avoid confusion with experiment K1).
Scripts and logs: `theory_scripts/marked/`. They are small synthetic checks of formulas, not evidence about DSEC, except `scales.py`, which measures two scales on real windows and is marked so.
Citations marked [CHECK] are from memory. `k1.log` was not read.

| # | Claim | Status |
|---|---|---|
| M1 | Marked score is proper at every bandwidth; tie set = motions preserving the density of *each* polarity; contained in the unmarked tie set | **proved** (needs per-polarity stationarity) |
| M2 | Extra margin from polarity = expected Bernoulli KL; at h = 0 it is the conditional information I_θ(time; polarity \| trajectory) | **proved**, identity |
| M3 | "Polarity makes the tie set strictly smaller" | **true in general, false for the ideal noise-free camera with smooth motion**: there the exact tie sets are equal and polarity only adds margin |
| M4 | Lamp that scales each polarity's fixed pattern by any time function: truth exactly optimal | **proved** |
| M5 | Any periodic scene-attached flicker: gain of a wrong motion bounded as in FK2 | **proved** |
| M6 | "Polarity can only help under flicker" | **false**: a travelling polarity wave makes the marked score prefer a wrong motion that the unmarked score does not prefer |
| M7 | The better night score is explained by the theory | **no**. The theory says marks are harmless there, not that they help |
| M8 | Motion reversal: price up to H_b, attained; turn by φ costs φ²/8 nats | **proved** (turn formula: small φ, isotropic edges) |
| M9 | Anchored losses: truth is a global minimiser, no reward for collapse | **proved**; sharpness, entropy and variance are excluded by theorem |
| M10 | Photometric error with a learned image: truth is a minimiser | **proved** for the ideal camera under constant light |
| M11 | ... and it identifies the flow | **false**: explicit zero-loss solutions with wrong flow and wrong image |
| M12 | "Anchoring explains robustness to flicker" | **false as stated**: in a static flickering scene the true flow has the *worst* photometric loss |

---

## 0. Setting
Notation of `paper_theory.md` §0. An event is (x, m, t) with mark m in a finite set M; polarity is M = {+,−}. P_t(dx, m) is the law of (x, m) given t, with sub-densities p_t^m, Σ_m p_t^m = p_t, and mark share η_t(x) = p_t^+/p_t.
Motions act on x only: T̂(x, m) = (T x, m). This is again a cocycle, now on ℝ² × M. Smoothing acts on x only: p^{m,h} = p^m * G_h for each m.

    Q^{θ,m}_t = ∫W_t(s)(T_{s→t})_# p_s^m ds,     S^M_h(θ) = ∫π(t) Σ_m ∫ p_t^{m,h}(x) log( ε + Q_t^{θ,m,h}(x) ) dx dt.

Normalisation is by *all* events, so Σ_m∫Q^{θ,m} = 1. That is what `marked=True` computes; `code_check.py` compares it with this formula (largest difference 1.9e-6; visibility off, no jitter).

**(S^M)** (T*_{s→t})_# p_s^m = p_t^m for a.e. s, t and every m. This is (S) plus: the share of ON events at a scene point does not change with time.

---

## 1. Properness, tie set, information gain

### 1.1 Theorem M1
**Assumptions.** h > 0, ε = 0, full Gaussian, no visibility factor. For (b), (c): (S^M); for (c) also π > 0 a.e. and w > 0 on (−τ, τ).
**Statement.** (a) S^M_h(θ) ≤ −∫πH(P^h_t)dt, with equality iff Q^{θ,m}_t = p_t^m for all m and a.e. t. (b) The truth attains it at every h. (c) θ ties with the truth iff (T^θ_{s→t})_# p_s^m = p_t^m for every m and a.e. (s,t).
(d) With a floor ε, no θ beats the truth by more than log(1+δ^M_ε), δ^M_ε ≤ |M|ε|D| + P(x̃ ∉ D).
**Proof.** Theorem A, on the space ℝ² × M with reference measure Lebesgue ⊗ counting. The steps that use the space are:
(1) S^M = −∫π[H(P^h) + KL(P^h‖Q^h)], valid because p^{m,h} is bounded with bounded second moment and M is finite. Where P^h(·,m) > 0, Q^h(·,m) may vanish for a wrong θ; then KL = ∞ and the inequality holds.
(2) KL = 0 iff P^h = Q^h iff, for each m, p^m * G_h = Q^m * G_h, iff p^m = Q^m, since the transform of G_h has no zero.
(3) Tie step: with ν_t = (T̂_{t→0})_# P_t on ℝ² × M, a tie means ν_t = ∫W_t(s)ν_s ds. For bounded measurable φ(x,m), g(t) = ∫φdν_t satisfies g = Wg, and the reversible quadratic form of A.1(iv) makes g constant. Take φ = φ(x)1{m = m₀}.
(d) Prop. A.2 summed over m: Σ_m∫εp^m/(ε+p^m) ≤ |M|ε|D| + P(x̃ ∉ D). ∎

**Containment.** Summing Q^{θ,m} = p^m over m gives Q^θ = p. So every motion that fits the marked law exactly fits the unmarked law exactly. No stationarity is needed for this direction.
**Plain sentence.** With enough events the true motion is still a best answer, and any rival must now carry ON events onto ON events and OFF onto OFF.
**Limits.** Population statement. (S^M) is stronger than (S); sections 2 and 3 treat its failure. Same departures of the code as in A.5 (3h cut, anchor-side visibility).

### 1.2 Theorem M2 (what polarity adds)
Let η^h = p^{+,h}/p^h be the observed and ζ^θ = Q^{θ,+,h}/Q^{θ,h} the predicted ON share at an anchor, and KL_B the KL between two mark distributions.

    S^M_h(θ) = S_h(θ) − E H(m | x̃, t) − E KL_B( η^h_t(x̃) ‖ ζ^θ_t(x̃) ).                                       (1)

Hence, with J^θ = E KL_B(η^h‖ζ^θ):   margin_M(θ) = margin(θ) + J^θ − J^{θ*},   where margin(θ) = S(θ*) − S(θ).          (2)

* Under (S^M), J^{θ*} = 0 and **the marked margin is never smaller**: margin_M(θ) = margin(θ) + J^θ. The gain is at most what the marks can carry.
* Without (S^M), it can be smaller by at most J^{θ*}.
* For h = 0, w ≡ 1, C¹ cocycle motions, finite entropies, with Y = T^θ_{t→0}(x) the trajectory label:

      −S^M_0(θ) = E_t H(p_t) + E H(m|x,t) + I_θ(t; Y, m),      I_θ(t; Y, m) = I_θ(t; Y) + I_θ(t; m | Y).               (3)

**Proof.** (1): log Q^{θ,m} = log Q^θ + log ζ^θ(m); the last term averages to −H(m|x̃,t) − KL_B. (2): subtract. (3): Q_t = (T̂_{0→t})_# ν̄ and KL is invariant under the bijection T̂, so ∫πKL(P_t‖Q_t) = ∫πKL(ν_t‖ν̄) = I(t;(Y,m)). Chain rule. ∎

**Reading.** The unmarked score asks that *which trajectory fires* be independent of *when*. The marked score adds: *with which sign it fires* must also be independent of when, given the trajectory.
**Check** (`identity.py`, 1-D torus). Residual of (1): at most 2e-15. Stationary marks: margins at 2, 5, 20 px/window were 0.0015, 0.0086, 0.0568 unmarked and 0.0048, 0.0268, 0.1456 marked. Uniform density with varying ON share: unmarked 0, marked 0.0088.
**Limits.** The size of J^θ depends on the scene. A larger margin in nats is not a smaller end-point error.

**The cost.** Each anchor keeps only same-sign neighbours. In N5 the bound becomes D_N ≤ E[1/n_{e,m} + B e^{−n_{e,m}/8}] with n_{e,m} the effective number of *same-sign* neighbours: about half, so about twice the finite-sample defect.
N4 still holds: given the anchor's mark, E log(b + Σ_j K_j 1{m_j = m}) is concave in the sub-density of that mark, and Jensen over the uniform anchor applies unchanged. So marks create no reward for herding noise.

### 1.3 Proposition M3 (when the tie set is strictly smaller)
Dense C¹ velocity fields, error δ = f^θ − f*, label coordinates, (S^M).
* **(a)** θ ties iff div(p^m δ) = 0 weakly for every m. If p, η are C¹ on U = {p > 0}, this is: **div(pδ) = 0 and δ·∇η = 0 on U**.
  *Proof.* First line: A.2(1) for each m. Second: div(p^+δ) = η div(pδ) + p δ·∇η. ∎
* **(b) Strictly smaller** iff some unmarked tie has δ·∇η ≠ 0 somewhere on U: the rival slides events across a change of ON share. On a simply connected part of U in 2-D, unmarked ties are pδ = J∇ψ with ψ arbitrary (a function of two variables); marked ties also need ∇ψ ∥ ∇η, so where ∇η ≠ 0, ψ is locally a function of η alone (one variable).
* **(c) Binary marks can never finish the job.** They remove one direction. Ties of type (b) remain in 2-D.
* **(d) The ideal camera gains nothing in the exact tie set.** Noise-free events of a smooth image have intensity |H|, H = v·∇L (in the limit of small thresholds), and sign −sign H; so p^± = H^∓/Z and η ∈ {0,1}. **If H is Lipschitz and δ is bounded and C¹, then div(|H|δ) = 0 ⇔ div(H^+δ) = div(H^−δ) = 0.** The tie sets are equal.
  *Proof.* "⇐" is a sum. "⇒": let χ_k = min(kH^+, 1) and test div(|H|δ) = 0 with φχ_k: ∫χ_k|H|δ·∇φ = −∫φ|H|δ·∇χ_k. On {0 < H < 1/k}, |H||∇χ_k| ≤ (1/k)·k|∇H| ≤ Lip(H), and that set shrinks to measure zero on the support of φ. Elsewhere ∇χ_k = 0. So the right side tends to 0 and the left to ∫H^+δ·∇φ. ∎
  Reason in words: ON and OFF regions are separated by lines where nothing fires, and a smooth motion cannot carry events across them unnoticed.

**So where does the measured gain come from?** From margin, not from exact ties: J^θ > 0 when a *finite* error, or the blur h, brings ON events onto OFF events (thin bars, stripes, textures whose opposite edges are a few pixels apart), and when noise makes η lie strictly between 0 and 1.
**Plain sentence.** Polarity does not remove new blind spots for a perfect camera and smooth motion; it makes near-misses between opposite edges more expensive.
**The paper must not say** "polarity shrinks the set of ambiguous motions" without the qualification in (b) and (d).

---

## 2. Flicker

At a lit point the sign alternates, so η_t(y) swings between 0 and 1 and (S^M) fails badly: J^{θ*} = I_{θ*}(t; m|Y) at h = 0, up to log 2 = 0.69 nats, and it does **not** shrink with the number of cycles n. Theorem E1 alone would therefore allow a large bias. The question is whether a motion can *collect* it.

### 2.1 Theorem M4 (one lamp, fixed patterns: exact)
**Assumptions.** Rates λ_t^m = a_m(t) f_t^m with (T*_{s→t})_# f_s^m = f_t^m and *arbitrary* functions a_m(t) ≥ 0, different for ON and OFF. Any symmetric w. Full kernel, h > 0, no visibility factor.
**Statement.** The truth maximises S^M_h exactly (up to log(1+δ^M_ε)). No periodicity and no minimum number of cycles is needed.
**Proof.** Normalise ∫f^m = 1. Then p_t^m = c_m(t) f_t^m with Σ_m c_m(t) = 1. Q_t^{θ,m} has total mass c̄_m(t) = ∫W_t(s)c_m(s)ds, **the same for every θ**, since transport preserves mass. Write Q^{θ,m,h}_t = c̄_m(t) g^{θ,m}_t with g a probability density. At the truth g^{*,m}_t = f^{m,h}_t. So
S^M(θ) − S^M(θ*) = Σ_m∫π c_m(t) ∫f_t^{m,h} log(g^{θ,m}_t/f^{m,h}_t) = −Σ_m∫π c_m KL(f^{m,h}_t‖g^{θ,m}_t) ≤ 0. ∎
**Plain sentence.** If a lamp makes all ON events and all OFF events of the scene rise and fall together, no wrong motion can profit, whatever the rhythm.
**Limits.** Motion events and lamp events must share the pattern f^m. Real scenes mix them; then use M5.

### 2.2 Theorem M5 (flicker averaging with marks)
**Assumptions.** Those of FK2 for each mark: w ≡ 1, label rates ν_·^m(y) periodic with period 1/n, n ≥ 1, for a.e. y; phases may differ by point, by lamp and by sign. G^m_t(y) = (G_h * log[(ε+Q^{θ,m})/(ε+Q^{*,m})])(T*_{0→t}y), absolutely continuous in t.
**Statement.** With p̄^m(y) = ∫πp_t^m(y)dt and D^M_ε(θ) the marked analogue of D_ε (D^M_0 = ∫πKL(Q*^M‖Q^{θ,M}) ≥ 0),

    S^M(θ) − S^M(θ*) ≤ −D^M_ε(θ) + (2/⌊n⌋) Σ_m ∫ p̄^m(y) TV_t[G^m(y)] dy.

**Proof.** S^M(θ) − S^M(θ*) = Σ_m∫∫π p_t^m G_t^m. Split πp_t^m = πp̄^m + r^m. The first part is −D^M_ε. For the second, B^m(t,y) = ∫₀ᵗr^m satisfies B^m(0) = B^m(1) = 0, so ∫∫r^mG^m = −∫∫B^m∂_tG^m. Let U^m = ∫₀ᵗν_s^m ds/Λ, non-decreasing with U^m(1) = p̄^m.
FK2's estimate uses only monotonicity and periodicity of U, so |U^m − tp̄^m| ≤ p̄^m/⌊n⌋; and |Π(t) − t| ≤ 1/⌊n⌋ by summing over m and y. Then |B^m| = |(U^m − tp̄^m) − (Π − t)p̄^m| ≤ 2p̄^m/⌊n⌋. ∎
**Corollary.** With curvature D^M(θ_A) ≥ κ_M A² and Σ∫p̄^mTV_t[G^m] ≤ c_M A: shift ≤ 2c_M/(κ_M⌊n⌋), gain ≤ c_M²/(κ_M⌊n⌋²). By data processing κ_M ≥ κ can be taken. **No order holds between c_M and c**, so the bound does not say which score is shifted less.

**Check** (`flicker_marks.py`, 60% lamp events in antiphase ON/OFF bursts, plus steady edges). Mark price at the truth 0.362 nats at every n. No violation of the bound at the tested speeds.

| n | best wrong speed, gain: marked | unmarked | margin at 5 px error: marked / unmarked |
|---|---|---|---|
| 1 (phase lag) | +0.150 px, 1.7e-4 | +0.075, 4.0e-5 | 0.093 / 0.074 |
| 5 | +0.025, 6.5e-6 | +0.025, 1.2e-6 | 0.101 / 0.079 |
| 10 | +0.025, 9.8e-7 | 0, 0 | 0.101 / 0.080 |

The marked score is pulled *more* by flicker than the unmarked one, by a negligible amount, and has a larger margin. That larger margin comes from the steady edges.
**Plain sentence.** Although ON and OFF alternate at each point, a motion that does not itself oscillate at the lamp's rate cannot use the alternation, so the marked optimum moves by O(1/n) under the curvature conditions.

### 2.3 Counterexample M6 (polarity can make it worse)
Total density uniform and constant; ON share a wave: η_t(y) = ½[1 + a sin 2π(y/ℓ − nt)], n a whole number. For a wrong constant speed error u (w ≡ 1, second order in a, h ≪ ℓ, otherwise a → a·e^{−2π²h²/ℓ²}),

    S^M(u) − S^M(0) = (a²/4) · sinc²(n − u/ℓ) + O(a⁴),       sinc z = sin(πz)/(πz).

*Proof.* A source at s lands at x − u(t−s) → the predicted share is ½[1 + a Im(c_t e^{2πix/ℓ})], c_t = e^{−2πiut/ℓ}R, R = ∫₀¹e^{2πi(u/ℓ−n)s}ds, |R| = |sinc(n − u/ℓ)|. Expand log(1+z) = z − z²/2: the cross term gives a²|R|²/2, the square −a²|R|²/4. ∎
* **At u = nℓ the wrong motion follows the wave** and gains the whole price: 1 − log 2 = 0.307 nats for a = 1, h → 0. The unmarked score is indifferent. If the total density also carries a faint pattern whose unmarked margin at u is below 0.307, the unmarked score picks the truth and the marked score picks the wave.
* **Near the truth**, gain ≈ a²u²/(4n²ℓ²). So a density signal with margin κu² keeps the truth locally best iff κ > a²/(4n²ℓ²): the O(1/n²) law, with its constant.
* Check: a = 0.3, u = 5, n = 1: 0.00121 against 0.00121; a = 1 at resonance 0.2996 (h > 0 lowers 0.307); second-order value 0.246 there, as expected inaccurate for a = 1.

**When is it dangerous?** When nℓ is inside the range of possible speed errors. Lamps on three mains phases spaced D px apart have ℓ = 3D, so at n = 10, D = 10 the wave runs at 300 px/window: out of range. A slow variation (n ≈ 1) over a few tens of pixels is in range: dimming signs, headlights sweeping, short windows.

### 2.4 Does this explain the night result? No.
* Measured: day 3.84 → 3.23 (−0.61), night 2.58 → 1.96 (−0.62), 5/5 seeds. **The gain is equally large by day**, where there is no 100 Hz flicker. So the data show a general gain that survives flicker, not a gain *because of* flicker.
* The theory predicts exactly "survives" (M4, M5). For a pure lamp area with one pattern for both signs, marks add almost no margin (the g^{θ,+}, g^{θ,−} of M4 differ only by O(1/n) once averaged).
* **What is unexplained:** why 0.6 px; whether it comes from larger margin or from easier optimisation. Two controls would tell:
  (i) *random marks*: replace each event's sign by an independent fair coin in the loss only. This keeps the halved neighbourhood and removes the information; the population score becomes S − log 2. If EPE is as good as with true signs, polarity information is not the reason.
  (ii) report J^θ separately on lamp tiles and other tiles. Theory: small on pure lamp tiles.

---

## 3. Reversal and change of direction

A scene point with gradient g fires at rate ∝ |g·v_t| with sign −sign(g·v_t). When v_t crosses the line g·v = 0 the sign flips.

### 3.1 Theorem M8
**(a) Price, any θ.** S^M(θ) − S^M(θ*) ≤ Γ^M ≤ I_{θ*}(t;Y) + I_{θ*}(t;m|Y). For a point whose sign flips once, with share α(y) of its events before the flip, the second term is E_Y H_b(α(Y)) ≤ log 2, H_b(α) = −α log α − (1−α)log(1−α).
*Proof.* E1 on ℝ² × M, data processing, chain rule. Given Y the sign is a function of t, so I(t;m|Y) = H(m|Y). ∎
**(b) Attained.** Exact reversal at share α, equal speeds. *Grating*, alternating ON/OFF edges at equal spacing d ≫ h: the motion that also jumps by d at the reversal gains exactly H_b(α). *One bar* (one ON, one OFF edge): gain ½H_b(α). The unmarked score is indifferent on the grating and *loses* ½H_b(α) on the bar.
*Proof.* At the truth an anchor sees only same-sign sources from its own phase: density α (or 1−α) times the edge density. After the jump the other phase's opposite-type edges land on it with the right sign: for the grating at every edge, for the bar at one of two. The log ratio is −log α or −log(1−α); average. ∎
**(c) Small errors: no bias, less power.** If opposite-sign edges stay further apart than the kernel reach after the displacement, then S^M = const + α S^{[phase 1]} + (1−α) S^{[phase 2]}: same-sign pairs never cross the flip. The truth stays locally optimal. For a small constant speed error, the curvature falls to **α³ + (1−α)³** of the unmarked one, i.e. ¼ at α = ½.
*Proof.* To second order the loss of an isolated edge blurred to width σ is u²E[(t − s̄)²]/(2σ²), s̄ the mean source time. That is u²L²/(24σ²) on a phase of length L; weight by phase share. ∎ And nothing ties the position before the flip to the position after it.
**(d) A turn by angle φ at mid-window**, constant speed, edges with uniformly distributed normals. Extra price of the marks = **φ²/8 nats** for small φ.
*Proof.* Edges flip when their normal lies in a wedge of total width 2φ. There the two rates are sin z, sin(φ−z), z ∈ (0,φ). The mean rate is φ/2 and the price H_b(z/φ). ∫₀^φ(φ/2)H_b(z/φ)dz = φ²/4, as ∫₀¹H_b = ½. Two wedges, divided by ∫₀^{2π}|cos| = 4. ∎

**Check** (`reversal.py`). Jump gain at α = ½: 0.6931 (grating), 0.3466 (bar); at α = ¼: 0.5623, 0.2812: equal to H_b and ½H_b to 4 digits. Curvature ratio 0.250 and 0.438, as predicted.

| turn | 5° | 10° | 30° | 90° | 180° |
|---|---|---|---|---|---|
| extra price of marks (nats) | 0.0010 | 0.0038 | 0.034 | 0.277 | 0.693 |
| φ²/8 | 0.0010 | 0.0038 | 0.034 | 0.308 | – |
| rate-change price, both scores | 0.0032 | 0.0100 | 0.052 | 0.140 | 0 |

For gentle turns the marks cost less than what both scores already pay for changing rates.
**Plain sentence.** Gentle turns cost almost nothing; a true back-and-forth motion inside one window splits the evidence in two and, on stripes, lets a jump of half a period win.
**Limits.** These are prices in nats, not pixel errors. With straight trajectories (K = 1) neither the truth nor the jump is in the model, so (b) concerns K > 1. Expect trouble with hand-held shake or vibration, not with 100 ms driving windows.

---

## 4. What does "anchored to raw measurements" mean?

### 4.1 Definition
A *scene class* 𝒮 is a set of laws P of raw data, each with its true motion θ* and nuisance ψ* (for example an image). Let ω = (θ, ψ). A loss J_P(ω) is **anchored on 𝒮** if

    J_P(ω) = E_P[ ℓ_c( z, a_ω(c) ) ],     a_ω(c) ∈ A_c,

* **(A1) fixed target.** The target z, the context c and any weights are functions of the raw data only. ω enters only through the prediction a_ω. Action sets A_c and ℓ_c do not depend on ω or P.
* **(A2) calibrated truth.** For P ∈ 𝒮, a_{ω*}(c) minimises E_P[ℓ_c(z, a)|c] over A_c for a.e. c.

It is **anchored without self-reference** if also **(A3)**: the prediction for z, including any fitted ψ, does not use z.

| loss | target z | context | prediction | ℓ | A1, A2 | A3 |
|---|---|---|---|---|---|---|
| anchored score | position (smoothed) | time | transported density of the others | log | yes, under (S) | yes (leave-one-out) |
| marked score | (position, polarity) | time | transported density per polarity | log | yes, under (S^M) | yes |
| photometric error | polarity·C | pixel, this and previous event time | L(x'_k) − L(x'_{k−1}) | absolute | yes, constant light, ideal camera | **no**: L is fitted to the same polarities |
| sharpness, variance, warped entropy | none fixed | – | – | – | **no** (4.3) | – |

### 4.2 Theorem M9 (what anchoring guarantees)
* **(i) No reward beyond the truth.** On 𝒮, J(ω) ≥ J(ω*) for *every* ω: collapse, folding, any nuisance.
* **(ii) Ties** are exactly the ω whose prediction is optimal for a.e. context.
* **(iii) Price of a wrong model.** For any P, also outside 𝒮, J(ω*) − J(ω) ≤ Γ := J(ω*) − E inf_a E[ℓ_c(z,a)|c]. Γ is computed at the truth and does not depend on the rival.
* **(iv) Mixtures.** For total loss U + λJ with U ≥ 0, a rival that beats the truth must satisfy J(ω) − J(ω*) < U(ω*)/λ.

**Proof.** (i), (ii): condition on c and use (A2), then average; by (A1) the law of c is the same for every ω. (iii): J(ω) ≥ E inf_a. (iv): λ(J(ω) − J(ω*)) < U(ω*) − U(ω) ≤ U(ω*). ∎

**What it does not guarantee.** (1) That the truth is the *only* minimiser. (2) Anything outside 𝒮 beyond Γ, and Γ can be as large as the whole loss (4.5). (3) Anything about descent. (4) If (A3) fails, anything about over-fitting: a flexible ψ can explain z for a wrong θ.

**Honest remark on the strength of the definition.** On the class level it is nearly a restatement: any loss minimised at the truth on all of 𝒮 can be forced into this form with a trivial target. The content is not the class but the *certificate*: a fixed raw target gives (i) by a one-line argument and Γ as an explicit price. A reviewer will see this; say it first.

### 4.3 Proposition (sharpness-type losses are excluded)
Take 𝒮 to contain the static-edge scenes of C2 and one static textured scene, with motions including those of C2 and total contraction. Then 1/focus (fixed or random t_ref), variance and warped-image entropy are **not** anchored on 𝒮, in *any* representation.
*Proof.* Anchored implies (i). C2 gives a motion with strictly smaller E[1/G] than the truth. B1(i) gives strictly larger variance and strictly smaller entropy for contraction. ∎
What goes wrong structurally: the pixel at which an event is judged, and the image it is judged by, both move with θ. For entropy the missing piece is explicit: warped entropy = anchored loss + mean log-Jacobian (F2).
**Limits.** Exclusion concerns the bare data term. Regularised losses are not covered.

### 4.4 The photometric error with a learned image
For event k at pixel x with predecessor k−1: ε_k = L(x+(1−t_k)v) − L(x+(1−t_{k−1})v) − p_kC.

**Proposition M10.** Ideal camera, constant light, velocity v(x) constant over the window, L* the image at t = 1: ε_k = 0 for all k at (v, L*). So the truth is a global minimiser and collapse is not rewarded. *Proof.* Equation (1) of Guo et al.; loss ≥ 0. ∎

**Theorem M11 (degenerate solutions, all with loss exactly 0).**
* **(a) Ramps.** If L*(y) = g·y, every (v', g') with **g'·v' = g·v** has zero loss: any speed, any direction not orthogonal to g', including v' = −v with g' = −g. *Proof.* Both sides change by −(t_k − t_{k−1})g·v. ∎
* **(b) Any image, one usable pair per pixel.** Let L' be any continuous image such that, for each pixel, L'(x+(1−t_k)u) − L'(x+(1−t_{k−1})u) takes values on both sides of p_kC as u varies. Then some flow v'(x) gives zero loss. *Proof.* It is continuous in u and 0 at u = 0; intermediate value theorem. ∎
  Explicit: L'(y) = g'·y for an **arbitrary** g' ≠ 0, v'(x) = −p_k C g'/(|g'|²(t_k − t_{k−1})). The same works with many pairs per pixel if their signs and intervals are equal. The network paints a ramp in any direction and outputs the local event rate as flow.
* **(c) Isolated pixels.** If the paths of different pixels do not share image cells, any v' long enough to separate the samples has zero loss, with L' the running polarity sum along each path.
* **(d) Constant wrong flow, dense events (threshold → 0).** Let L* be C² on the plane, H = v·∇L*, and v' = v + δ ≠ 0. Some image makes v' exact **iff δ·∇H = 0 everywhere**, i.e. ∂_δ∂_vL* = 0.
  *Proof.* Zero loss means v'·∇L'(x+av') = H(x+av) for all x, a ∈ [0,1]. At a = 0, v'·∇L' = H. Substituting, H(x+av') = H(x+av): H is invariant under aδ. Conversely, if so, solve v'·∇L' = H by integrating along lines in direction v'. ∎

**Consequence of (d), a point in favour of the framing.** For constant errors and the ideal camera the anchored scores need |H| (or H^±) invariant along δ. H is continuous, so this is the same condition δ·∇H = 0. **For rigid errors the density score and the photometric error with a free image have the same exact blind spots**, the aperture direction and constant event rate along δ.
For *dense* flow they part: the photometric error has a second unknown field and (b) applies; the anchored score has no nuisance and its ties are only the density-preserving motions.
How much freedom? Two unknowns per pixel in v', plus one in L'. In orders of time, order 0 fixes v'·∇L' and order 1 one more combination, so about two usable pairs per pixel can be absorbed for a generic image (a count, not a theorem). DSEC windows have a few events per pixel. What removes these solutions in practice is smoothness: flow TV and 16-px pooling.

**Proposition M11′ (zero flow).** At v ≡ 0 the loss is exactly C for every image. The gradient in L vanishes for v ≡ 0 (both samples coincide) and the gradient in v vanishes for constant L. So **(v = 0, L = constant) is a stationary point** although it has the highest loss that a constant image or zero flow can give.
Check (`saddle.py`, repository code): |∂L| = |∂v| = 0 there; each becomes non-zero as soon as the other variable leaves it.
This is relevant to the invalid K1 arms: our intensity channel starts at zero, and a strong flow TV drives the flow to a constant. That is consistent with the reported collapse to zero flow; it is not shown to be the cause.

**Checks.** `phe.py` (repository code): in (a) loss/C = 0.0000 for (0,20), (−20,0), (5,5) with matching ramps when v = (20,0), and 1.0000 at zero flow; in (b), random signs and times: 1e-6. `phe_lp.py` (1-D, *best* image for each flow by linear programming, true v = 12):

| scene | v = −12 | 0 | 6 | 9 | **12** | 15 | 20 | 30 |
|---|---|---|---|---|---|---|---|---|
| two-sine texture | 0.843 | 1.000 | 0.400 | 0.187 | **0.012** | 0.178 | 0.444 | 0.668 |
| ramp | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| texture + lamp, n = 10 | 0.853 | 1.000 | 0.640 | 0.496 | **0.450** | 0.506 | 0.658 | 0.777 |

So with *rigid* flow and texture the loss identifies the truth well, also under a lamp; it is the *dense* freedom that is dangerous.

### 4.5 Theorem M12 (photometric error under flicker)
* **(a) The truth is not calibrated.** Static scene, lamp: the true flow v = 0 has loss exactly C for every image, while for every v', inf_L loss ≤ C (constant image). **The truth is the worst flow.** Γ = C, the entire loss. So M9 gives no protection.
* **(b) But rigid and slow flows cannot profit much.** Always |ε_k| ≥ C − p_kΔ_k, Δ_k the predicted increment, and Σ_kp_kΔ_k = ∫p_x(t)·(d/dt)L(x+(1−t)v(x))dt, where p_x(t) is the sign of the next event. If all pixels of a lit area R share p(t), with mean p̄ and |∫₀ᵗ(p − p̄)| ≤ c/n,

      loss ≥ C − (1/N)[ |p̄||∫F| + (c/n)·TV(F) ],     F(t) = d/dt ∫_R L(x+(1−t)v(x))dx.

  For constant v, F is a flux through the boundary of R only. *Proof.* Integrate by parts in t; divergence theorem. ∎ This is the same averaging as in FK2 and M5: an alternating sign cancels against anything slow.
* **(c) Oscillating flow can profit.** With stripes L of wavelength V/n and v(x) = ±V switching sign every half stripe, predicted increments follow the lamp at every pixel. The flow then has wavelength V/n: 3 px at V = 30, n = 10.

Check, 1-D lamp area, best image, loss/C, true v = 0:

| events/px | true flow | rigid 12 to 41 px | zigzag ±30 px, 3-px period |
|---|---|---|---|
| 28 to 38 (`phe_common.py`) | 1.000 | 0.94 to 0.98 | 0.55 to 0.66 |
| about 10 (`phe_lp.py`) | 1.000 | 0.60 to 0.93 | 0.17 to 0.28 |

At few events per pixel the free image already fits timing noise for a *rigid* wrong flow. That is the failure of (A3).
**Limits.** (b) needs a common p(t); the simulation used random thresholds too and found a larger gain at low counts.

### 4.6 Verdict on the framing
**"Anchored" survives as a statement about collapse, not as an explanation of flicker robustness.** On a uniformly lit flickering area the three families behave differently, and this is the precise version the paper can use:

| loss | herding events into ridges inside the area |
|---|---|
| sharpness, variance | **rewarded** (FK6, FK9; for variance at every density) |
| photometric error | about **neutral** for smooth flow: loss stays near C whatever the flow (M12b) |
| anchored and marked score | **penalised** in expectation (N4 for each polarity; KL > 0) |

So in Guo's *combined* loss, sharpness still pays for herding inside pure lamp areas and the photometric term does not oppose it there: in M9(iv), J(ω) − J(ω*) ≈ 0. What must oppose it is flow smoothness, pooling and textured neighbours. **Attributing Guo's robustness to anchoring alone is not supported by this analysis.**

*Usable sentence.* "Losses that score fixed raw measurements cannot be improved beyond the truth by moving the events, when the measurement model holds; our score additionally needs no auxiliary image, and stays near-optimal under fast flicker because the alternation averages out."
*Not usable.* "The photometric error is robust because it is anchored." "Anchoring identifies the flow."

---

## 5. The general problem

**Data.** Observations (x, m, t): x ∈ ℝ^d, a mark m in a finite set M (class label, colour bin, polarity, reflectance bin), and an index t from a probability space (time, frame number, sensor, domain). Unknown bijections T_{s→t} with the cocycle property act on x, and possibly on marks by a known measurable bijection (for example rotating a normal; then use a standard Borel mark space and an injective mark smoothing).
**Stationarity.** The true maps carry the joint law of (x, m) at s to that at t.

**Theorem G.** Let w be symmetric, bounded, with positive normaliser, and let the graph {(s,t): w(s,t) > 0} be connected in the sense that ∬π π w (g(s)−g(t))² = 0 forces g constant a.e. Let the smoothing kernel's transform vanish at most on a set with empty interior and the laws have compact support (or let the transform have no zero). Then:
(1) the marked leave-one-out transport score is proper at every bandwidth, with ties exactly the motions preserving every mark's density;
(2) the unmarked tie set contains the marked one, and the extra margin is E KL_B, as in M2;
(3) for C¹ flows in ℝ^d with C¹ densities, **if the map x ↦ (P(m|x))_m has rank d a.e. on {p > 0}, the true motion is the only tie there**. This needs at least d+1 mark values;
(4) M9 holds verbatim for any (z, c, ℓ).
*Proof.* (1), (2): the proofs of M1 and M2 use only bijectivity, the cocycle property, injectivity of smoothing (for compact support the transforms are analytic, so agreement on an open set suffices) and the quadratic form. (3): M3(a) gives δ·∇η_m = 0 for every m, so δ is orthogonal to a spanning set. (4): no geometry is used. ∎

**(3) is the general lesson:** marks replace regularisation exactly to the extent that their *shares* vary in enough independent directions. Binary polarity gives rank ≤ 1 in the plane: help, never sufficiency. Hard labels (shares 0 or 1) have ∇η = 0 inside each class and give rank 0: they stop mixing between classes, and nothing else (the analogue of M3(d)).

**Instances.** LiDAR sweeps with reflectance or semantic labels; localisation microscopy with colour channels; particle images with dye classes; groupwise registration of point sets (t = subject); aligning feature clouds across domains (t = domain, m = class label or pseudo-label).
**Limits.** Occlusion and changing visibility break stationarity (F1). Label noise at a constant rate per scene point keeps it and only lowers η's variation; label noise that depends on t (a domain-dependent classifier) breaks it, at price I(t;m|Y). In domain alignment stationarity means equal class proportions. In high dimension kernel densities fail at realistic sample sizes. None of these instances was tested.
**Prior art.** CPD and EM-ICP; colour and semantic ICP variants; spread divergences; optimal transport for domain adaptation with labels [all CHECK]. The construction is not new; the tie set, the information identity and the rank condition are the candidates for novelty [CHECK].

---

## 6. Predictions for experiment K1 (corrected arms), written without its results
**What I knew:** all of `PROTOCOL_PARITY.md` up to F1, including an early P1 seed in which the corrected sharpness loss gave 74.7 at night, and the coordinator's note that S+TV, S+B and A+B were invalid (zero flow, TV without 16-px pooling). So "S fails" is not a blind prediction. "Corrected" means: flow pooled over 16 px before TV and all losses.

**Scales that decide (real data, `scales.py`, 5 windows in each of 5 sequences, up to 200k events each).** Ground-truth flow: mean |∇F| = 0.09 to 0.18, so 10·TV of the **true** flow is 0.9 to 1.8. The focus term 1/G is 1.0 to 1.4, and moving from zero flow to the median true flow lowers it by only 0.01 to 0.12. The photometric term is at most about 30·C = 6. The anchored score's flow signal in our notes is about 0.25 nats.
* **For S+TV the TV of the true flow costs about as much as the entire focus term.** The loss optimum is then close to a constant flow per window, pooled or not. Pooling removes high frequencies, not this. For A+TV-type sums the imbalance is worse.
* **Before spending GPU time: check that flow units and the normalisation of the focus match Guo's code.** Their flow-only model (same two terms) reaches 3.13 on the test set, which a constant flow is unlikely to reach. If units differ, weight 10 is not their weight.

| # | Prediction | Reason | Confidence | Refuted if |
|---|---|---|---|---|
| Q1 | **S fails at night** (mean night EPE ≥ 3× A) | FK6 | high, not blind | below 2× A |
| Q2 | **S+TV does not fail catastrophically at night**; night EPE < 2× S+B. So K1's own P1 (for this arm) and P2 come out **against** the anchoring principle | herding with ℓ = 64, kA = 2 costs 10·TV ≈ 25 against at most 1.4 of focus | medium-high | night EPE ≥ 2× S+B in the mean |
| Q3 | S+TV is worse by day than S+B: over-smoothed or near-constant flow | TV scale above | medium-high | equal or better by day |
| Q4 | S+B is safe at night, but by smoothness as much as by the photometric term | 4.6 | high for safe; the attribution needs Q7 | any seed ≥ 2× A at night |
| Q5 | A is safe at night in every seed | M5, N4 | high | any seed ≥ 2× the A median |
| Q6 | A+B does **not** beat A on both day and night if TV stays at 10; it can by day if TV is rescaled to the anchored score | 1 to 1.8 of TV against about 0.25 nats | medium | lower mean on both sets at weight 10 |
| Q7 | **Missing arm, the decisive one: S + 30·PhE + pooling, no TV.** Predicted: clearly less robust at night than S+B, with errors concentrated in evenly lit lamp tiles | M12b, M9(iv) | medium | night EPE within 20% of S+B |
| Q8 | S + pooling alone still fails at night | pooling at 16 px allows herding at 64 px and more | medium | night EPE < 2× S+B |

If Q2 holds, the pre-set rule "if S+TV is safe, the principle is refuted as the explanation of Guo's robustness" applies, and the text should follow 4.6. If Q2 fails while S+B is safe, this section's account is wrong and the anchoring account gains real support.

---

## 7. Weakest steps, in the order a reviewer would attack
1. **The definition of anchoring is close to "the truth is a minimiser".** Its value is the certificate and Γ, not a new class.
2. **Polarity's benefit is not explained.** For the ideal camera the exact ties do not change (M3d); the gain must come from margin or optimisation, and we have no measurement that separates them.
3. **M5 leaves TV_t[G^m] as a scene quantity**, and does not order marked against unmarked.
4. **Nothing converts nats to pixels.**
5. **4.5(b) assumes one common polarity rhythm per area**; at low event counts the free image fits noise.
6. **The K1 predictions rest on loss optima** and on term scales from 25 windows (subsampled events, one t_ref, ground truth on valid pixels only). Networks may stop elsewhere; the zero-flow collapse is an example.
7. The photometric theorems are for the loss as written in the paper, velocity read at the raw pixel; our code reads it at the trajectory origin.
