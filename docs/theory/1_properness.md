# Theory for the ICML 2027 submission: the anchored score and what reference-frame losses lack

Scripts for every number quoted here: `/tmp/claude-1002/s/255081638430/scratchpad/theory/` (`a_check.py`, `a2.py`, `ef4.py`,
`b_check.py`, `b_repo.py`, `c_check.py`, `d_check.py`, `ef2.py`, `ef3.py`). They are tiny synthetic checks of formulas,
not evidence about DSEC. Citations marked [CHECK] were written from memory and must be verified before use.

| Part | Status | Result |
|---|---|---|
| A | proved, under stationarity and no field-of-view loss | proper at every bandwidth; ties = exact density-preserving motions; consistent at fixed h without h → 0; floor bias ≤ log(1+δ_ε) |
| B | proved | convex functionals are maximised by total collapse, with headroom growing with scene size; degree-1 focus has headroom at most 2σ_tot/σ and loses under random reference |
| C | equality with truth is **false**; two explicit counterexamples | the L1-gradient focus strictly prefers wrong smooth motions at every reference time |
| D | proved | anchor subsampling is exactly unbiased; IWE focus is not, under event subsampling or batch splitting |
| E | proved, often vacuous at DSEC settings | gap at the truth ≤ KL(observed ‖ transported) |
| F | proved; one candidate claim was false and is corrected | exposure theorem, entropy = anchored + log-Jacobian, corrected local comparison |

---

## 0. Setting

**Data.** Time has density π on [0,1]. Given t, an event position has law p_t, a probability measure on ℝ² supported in
a fixed compact set. p_t may be singular (edges). Events are independent.

**Motion.** θ gives maps T^θ_{s→t}: ℝ² → ℝ², jointly measurable bijections, continuous in x, with T_{t→t} = id and the
**cocycle property** T_{s→t} = T_{r→t} ∘ T_{s→r}. Fields of non-crossing trajectories satisfy this. θ* is the truth.

**Labels.** Fix time 0 and put ν^θ_t = (T^θ_{t→0})_# p_t: the law, at time t, of *which trajectory of θ* fires.

**Stationarity (S).** (T*_{s→t})_# p_s = p_t for a.e. s, t; equivalently ν*_t does not depend on t. This says each scene
point fires at a constant rate relative to the total and stays in view. Constant image velocity over the window gives
constant |∇M·v|, hence (S) away from the frame border.

**Score.** Let w ≥ 0 be symmetric and bounded, Z(t) = ∫w(t−s)π(s)ds > 0, W_t(s) = w(t−s)π(s)/Z(t). Put

    q^θ_t = ∫ W_t(s) (T^θ_{s→t})_# p_s ds,     p^h = p * G_h,   q^h = q * G_h,   G_h = N(0, h² I),
    S_{h,ε}(θ) = ∫π(t) ∫ p^h_t(x) log( ε + q^{θ,h}_t(x) ) dx dt.

ε = 0 unless stated. All of this describes the *full-Gaussian* kernel with no visibility correction. Section A.5 lists
where `AnchoredExact` departs from it.

---

## A. Properness at every fixed bandwidth, identifiability, consistency

### A.1 Theorem A (properness and exact tie set)
**Assumptions.** Section 0 and h > 0. For (iii): (S). For (iv): (S), π > 0 a.e. on [0,1], and w > 0 on (−τ, τ) for some
τ > 0.

**Statement.**
* (i) S_h(θ) = −∫π [ H(p^h_t) + KL(p^h_t ‖ q^{θ,h}_t) ] dt, where H(p^h_t) is finite.
* (ii) S_h(θ) ≤ −∫π H(p^h_t) dt, with equality iff q^θ_t = p_t for a.e. t.
* (iii) The truth attains the bound, for every h > 0.
* (iv) **θ ties with the truth iff (T^θ_{s→t})_# p_s = p_t for a.e. (s, t).** In particular the tie set does not depend on h.

**Proof.**
(i) p^h_t is bounded by 1/(2πh²) and has uniformly bounded second moment, so H is finite. q^{θ,h}_t is positive
everywhere, so the split is legitimate, with KL ∈ [0, ∞].
(ii) KL ≥ 0 with equality iff p^h_t = q^{θ,h}_t. The Fourier transform of G_h has no zeros, so this holds iff p_t = q^θ_t.
(iii) Under (S) every component of the mixture q*_t equals p_t.
(iv) "If" is immediate. For "only if", the cocycle property gives

    (T_{s→t})_# p_s = (T_{0→t})_# ν_s,   so   q_t = (T_{0→t})_# ∫W_t(s) ν_s ds   and   p_t = (T_{0→t})_# ν_t.

T_{0→t} is a bijection, so a tie is equivalent to ν_t = ∫W_t(s) ν_s ds for a.e. t. Take a bounded measurable φ and set
g(t) = ∫φ dν_t. Then g = Wg with W the Markov kernel above. W is reversible for the measure π(t)Z(t)dt because w is
symmetric, so

    0 = ⟨g, (I − W) g⟩_{πZ} = ½ ∬ π(t) π(s) w(t−s) (g(t) − g(s))² ds dt.

Hence g(s) = g(t) for a.e. pair with |s−t| < τ. Chaining overlapping intervals of length < τ makes g constant a.e. Use a
countable measure-determining family of φ: ν_t = ν a.e., which is the claim. ∎

**The cocycle property is needed.** Let p_t be uniform on [0,1]. Let sources from half of the times map by x ↦ x/2 and the
rest by x ↦ (x+1)/2. The mixture is uniform, a tie, although no single map preserves p. So a model with free per-event
velocities, or with folded (crossing) trajectories, has additional spurious ties.

### A.2 Corollaries: which motions tie
1. **Dense C¹ velocity fields.** θ ties iff div( p_t (f^θ − f*) ) = 0 weakly, for a.e. t.
   *Proof.* p_t = (T^θ_{s→t})_# p_s for all s, t iff p solves ∂_t p + div(p f^θ) = 0 (uniqueness for the continuity
   equation with C¹ velocity). Subtract the equation for f*. (Almost every (s,t) extends to all by weak continuity.) ∎
   * Where p = 0 the motion is unconstrained. Where p is smooth, ties are an infinite-dimensional family.
   * For line density ρ on a C² curve: the normal component is identified, and ρ·(tangential error) is constant along the
     curve. On an open curve the end-point condition forces that constant to be 0. On a closed curve one constant is free.
     In principle texture along an edge therefore resolves the aperture problem. On an edge of uniform density the
     information comes only from the ends, so it is weak in practice.
2. **Translations.** With p_t compactly supported, the truth is the unique tie: no compactly supported probability is
   invariant under a non-zero shift.
3. **Affine flows**, continuous in time, p_t not carried by a line. B = (T*_{s→t})^{-1} ∘ T^θ_{s→t} preserves p_s, so it fixes the
   mean and BΣBᵀ = Σ; that is, Σ^{-1/2} B Σ^{1/2} is orthogonal. The symmetry group of p_s is a closed subgroup of
   O(2). If it is finite, continuity from B = I at s = t forces B = I. So the truth is unique unless p_s is an affine
   image of a rotationally symmetric law.

### A.3 The ε floor
**Proposition A.2.** Let δ_ε(p) = ∫ ε p^h/(ε + p^h) dx, averaged over t with weight π. Under (S), for every θ and every ε > 0,

    S_{h,ε}(θ) − S_{h,ε}(θ*) ≤ log(1 + δ_ε),     δ_ε ≤ ε|D| + P(x̃ ∉ D) for every region D.

*Proof.* Under (S) q*^h = p^h. By Jensen the left side is at most log ∫π∫ p(ε+q)/(ε+p). For each t,

    ∫ p(ε+q)/(ε+p) = 1 + ∫ (q−p) p/(ε+p) = 1 + ε ∫ (p−q)/(ε+p) ≤ 1 + ∫ εp/(ε+p),

where the second step uses ∫(q−p) = 0. For the bound on δ_ε use εp/(ε+p) ≤ min(ε, p). ∎

* The truth is **not** exactly optimal at ε > 0. The unconstrained maximiser is the water-filling density (p/λ − ε)₊.
* With the code's ε = 0.01/(HW), the bias is at most about 0.01 nats, for every motion and every window. In the 1-D check
  the worst case over *all* densities q was 2.0e-4 nats against a bound of 2.9e-3. No zoom beat the truth.
* **Exact fix.** On a bounded domain D let a = ε|D| and draw a fraction a/(1+a) of anchors uniformly on D. The target is
  then the cross-entropy between (p^h+ε)/(1+a) and (q^h+ε)/(1+a), which is maximised at q = p for every ε. If p^h leaves
  mass η outside D the defect is at most η/(1+a), by the log-sum inequality. This costs about 1% extra anchors.

### A.4 Theorem A′ (consistency of the finite-N leave-one-out score, fixed h; closes O7 for fixed h)
**Assumptions.**
1. (x_i, t_i) are i.i.d. with density π(t)p_t; the p_t live in a common compact set.
2. Θ is a compact metric space and (θ, s, t) ↦ T^θ_{s→t}(x) is continuous for every x. The transported positions lie in a
   fixed ball B_R.
3. w is bounded and symmetric, with discontinuities on a null set (the window 1[|u| ≤ τ] qualifies), and inf_t Z(t) > 0.
4. h > 0 is fixed. K = G_h is the full Gaussian. z_i ~ N(0, I) are independent of the data.
5. ε_N → ε ≥ 0. (**ε = 0 is allowed.**)

**Statement.** With x̃_i = x_i + h z_i and S_N(θ) = (1/N) Σ_i log( ε_N + ρ̂^θ_{−i}(x̃_i) ):

    sup_θ |S_N(θ) − S_{h,ε}(θ)| → 0 almost surely.

Hence every limit point of argmax S_N lies in argmax S_{h,ε}. If moreover (S) holds:
* for ε = 0, argmax S_{h,0} is the tie set of Theorem A;
* for ε > 0, every θ in argmax S_{h,ε} satisfies S_{h,ε}(θ*) ≥ S_{h,ε}(θ) − log(1+δ_ε).

**Proof.**
*Step 1 (envelope).* All transported points lie in B_R, so ρ̂_{−i} is a weighted average of kernels at distance at most
|x̃|+R. Thus G_h(|x̃|+R) ≤ ρ̂_{−i}(x̃) ≤ 1/(2πh²), and |log(ε_N + ρ̂)| ≤ C(1+|z|²) for N large, uniformly in θ.
The same holds for log(ε + q^h).
*Step 2 (uniform law for the density).* Fix M. On (θ, x, t) ∈ Θ × B_M × [0,1] the summand
(y, s) ↦ w(t−s) G_h(x − T^θ_{s→t}(y)) is bounded and is continuous at each parameter for almost every (y, s). The standard
uniform law of large numbers for a compact parameter set and a dominated, a.s. continuous summand (Jennrich; Newey–McFadden
Lemma 2.4 [CHECK]) gives uniform a.s. convergence of the numerator, and likewise of the normaliser to Z(t) ≥ c > 0. Removing
one term changes numerator and denominator by O(1/N). So sup |ρ̂_{−i} − q^{θ,h}_t| → 0 on this set, for all i simultaneously.
*Step 3 (log).* There q^h ≥ c_M > 0, so log(ε_N + ·) is Lipschitz and the replacement error tends to 0 uniformly.
*Step 4 (outer average).* log(ε + q^{θ,h}_t(x)) is continuous in θ and dominated, so the same uniform law applies to its
average over (x̃_i, t_i).
*Step 5 (tails).* Anchors with |x̃_i| > M contribute at most (1/N) Σ C(1+|z_i|²) 1{|x̃_i| > M}, which converges to a quantity
that tends to 0 as M → ∞. Let N → ∞, then M → ∞. ∎

**Why this replaces Thm 5a.** The score is proper at fixed h, so h never needs to shrink. The conditions Nh² → ∞ and
ε_N → 0 and the likelihood cross-validation machinery are not needed.

**What is still false: exact properness of E S_N at small N.** With two events and a full Gaussian kernel, maximising E S_N means
minimising E|x̃_1 − T(x_2)|², whose best T is *constant*: contraction. For one isotropic blob (std 1, h = 1), the best contraction
factor of E S_N was 0.00, 0.45, 0.90, 0.95, 1.00 for 1, 3, 10, 30, 100 sources. Heuristically
(second-order expansion, not proved uniformly) the bias term is about −|supp p|/(8πh²N). Properness is a statement about
**many neighbours per anchor**, and sparse regions need a larger h or a prior.

### A.5 Where the implementation departs from the theorem
* **Kernel cut at 3h.** Sources use a truncated kernel while anchor noise is a full Gaussian, so the two sides are not
  matched. 1.1% of anchors have |z| > 3. Exact fix: draw z truncated to |z| ≤ 3. Theorem A(ii) then still holds: for
  compactly supported p and q the transform of p − q is analytic, and the kernel transform is non-zero on an open set.
* **Pixel quantisation** breaks (S) by a small displacement; Prop. E.2 bounds the effect.
* **Visibility correction** (`visibility=True`) is not covered here and is *not* exactly proper at finite h. See F.1.
* **The population claim is about full motions.** TV regularisation and network bias are outside it.

**Plain sentence.** With enough events, the truth is a best motion at any kernel width, and the only motions that tie are
those that carry the event density at each time exactly onto the density at every other time.

**Competitors.** Variance, entropy and Poisson: no (Section B). MPCM focus: no (Section C). Adding the exact log-Jacobian to
the entropy loss would restore the property as h → 0 (F.2).

**Limits on real data.** (S) fails when firing rates change (turning motion, lighting), at occlusions and at the frame
border; Section E prices this. Events within a pixel are not independent (refractory period).

---

## B. When does a reference-frame functional reward contraction?

Let μ be the non-negative measure of warped event weight, k ≥ 0 a blur kernel with ∫k = 1, and I_μ = μ * k. Rewards are
maximised. No mass is lost unless stated.

### B.1 Theorem B1 (convex functionals: collapse is the global optimum)
Let Ψ(μ) = ∫φ(I_μ(x))dx with φ convex and φ(0) = 0. Then:
* (i) For every μ of mass N, Ψ(μ) ≤ Ψ(N δ_c). If φ is strictly convex, equality holds iff μ is a point mass.
* (ii) If a part of mass mN collapses to a point, then Ψ ≥ Ψ(mN δ) + Ψ(rest), whatever the rest does.
* (iii) **Headroom.** Take φ(u) = u^α with α > 1, a straight-edge scene of length L, total normal blur σ_tot, and k Gaussian of width σ.
  Then, up to curvature, corners and ends,

      Ψ(mN δ) / Ψ(truth) = C_α m^α (L σ_tot / σ²)^{α−1},   C_α = (2π)^{(1−α)/2} α^{−1/2}.

*Proof.* (i) I_μ(x) = ∫ N k(x−y) dμ(y)/N, so Jensen gives φ(I_μ(x)) ≤ ∫φ(N k(x−y))dμ(y)/N. Integrate in x; each term
equals Ψ(Nδ). For strict φ, equality forces k(x−y) to be the same for μ-a.e. y, for a.e. x. Then k is invariant under the
differences of points of supp μ, and an integrable non-zero k has no non-zero period. (ii) Convex φ with φ(0) = 0 is
superadditive on [0, ∞). (iii) ∫G_σ^α over ℝ² = (2πσ²)^{1−α}/α. On the edge ∫(N/L)^α g^α = N^α L^{1−α}(2πσ_tot²)^{(1−α)/2} α^{−1/2}.
Divide. ∎

For α = 2 this is m² Lσ_tot/(2√π σ²), the κm² of THEORY.md Cor. 1.1.

**Coverage.**
* *Variance:* φ = u², because the mean is fixed when mass is.
* *Negative image entropy (EMin type):* φ = u log u.
* *Profile Poisson:* φ = k log k up to linear terms, on integer counts.
* *Negative-binomial pixel marginal with fixed shape r:* φ(k) = log Γ(k+r) − log Γ(k+1) plus linear terms. φ'' = ψ₁(k+r) − ψ₁(k+1),
  which is positive iff r < 1. So **collapse is favoured iff r < 1**, and for r > 1 the sign reverses. This settles the item
  marked "[verify analytically]" in Lemma 1(c), *for fixed r* [CHECK how ST-PPP sets r].

Strict convexity decides whether collapse wins. The growth exponent decides by how much, and for α > 1 the headroom is unbounded
in the scene length L.

### B.2 Theorem B2 (degree-1 focus: bounded headroom)
Let Ψ(μ) = ∫‖∇I_μ‖dx for a norm ‖·‖ on ℝ², and C_k = ∫‖∇k‖. Then Ψ is positively homogeneous of degree 1 and subadditive, and:
* (i) Ψ(μ) ≤ C_k μ(ℝ²). Equality holds at a point mass **and** at any set of points further apart than the kernel support.
* (ii) For a long straight edge scene the ratio C_k N/Ψ(truth) does not depend on L:

  | norm | point, per event | edge, per event | headroom |
  |---|---|---|---|
  | L2 gradient | √(π/2)/σ = 1.253/σ | 2/(√(2π)σ_tot) = 0.798/σ_tot | (π/2)·σ_tot/σ |
  | L1 gradient (MPCM) | 2√(2/π)/σ = 1.596/σ | 0.798(\|cos φ\|+\|sin φ\|)/σ_tot | between √2 and 2, times σ_tot/σ |

* (iii) Any motion keeping less than a fraction 1/headroom of the event weight is worse than the truth, whatever it does with it.
* (iv) **Random reference.** For the zoom path with |rate| → ∞, t_ref ~ U(0,1), out-of-frame events removed, and loss
  E_{t_ref}[1/Ψ], the loss tends to +∞.

*Proof.* (i) Triangle inequality; equality when the gradients have disjoint supports. (ii) Direct integration; the point values and the φ = 0 edge value were
checked numerically to 0.1%. (iii) From (i). (iv) Say the zoom contracts events with t > t_ref. In the limit only those
events stay in frame, so Ψ ≤ C_k N a with a = 1−t_ref (the weights 1−|t−t_ref| are ≤ 1). By Fatou,
liminf E[1/Ψ] ≥ ∫₀¹ da/(C_k N a) = ∞. ∎

**Honest reading: the L1 focus does not have zero reward for collapse.** At a *single fixed* reference that every
event can be contracted to, collapse beats aligned edges by up to a factor 2, times σ_tot/σ. With the repo's own IWE and Sobel
code, fixed t_ref = 0 and an extreme zoom, G rose by ×1.45 (no position noise) and ×1.94 (1 px noise); energy rose
×175 and ×263. With random t_ref the same zooms made E[1/G] 2.2 to 8.1 times *worse*. So MPCM is protected by three things together:
bounded headroom, lost mass, and the reciprocal averaged over random references.

Point (iv) uses the reciprocal, not degree 1. It applies equally to E[1/energy]. THEORY.md Thm 2 averages the reward F, not 1/F, so it
says nothing about losses of the form E[1/F].

**Plain sentence.** Losses that reward piling up events pay more the larger the scene, so collapse always wins eventually;
the gradient focus pays at most a factor of about 2, which losing half the events cancels.

**ATS.** Its score is bounded by the truth's population score for *every* motion (Theorem A), so no headroom exists. At small N see A.4.

**Limits.** The theorem is about optima, not about whether a regularised network reaches them.

---

## C. The L1-gradient focus does not have the truth as its population optimum

Notation: g is the N(0,σ²) density in 1-D, g(0) = 1/(√(2π)σ). Weights w_t ≥ 0 at reference t_ref are normalised to total M per period. No mass leaves
the frame. The truth is static; adding a common translation to truth and candidate changes nothing.

### C.1 Proposition C0 (any tangential motion is at least as good as the truth)
Take the straight edge x = 0 with uniform line density, and any motion that moves events only along the edge. Let R(y) be the blurred
line density of the warped events. Then I(x,y) = g(x)R(y) and

    G_L1 = ∫|∂_x I| + |∂_y I| = 2g(0)M + TV(R) ≥ 2g(0)M = G_L1(truth),
    G_L2 = ∫√(g'²R² + g²R'²) ≥ G_L2(truth),

both strict unless R is constant. *Proof.* Direct; ∫|g'| = 2g(0) and ∫g = 1. ∎

This holds at **every** t_ref, so it holds for E_{t_ref}[1/G]. It needs no smoothness, so it includes the MPCM
look-up table whenever that table is tangential on the edge.

### C.2 Theorem C1 (explicit smooth flow, with a wrong normal component too)
Let the candidate velocity be the autonomous field v(x,y) = (η, −A sin(ky)), A ≠ 0, a = t_ref − t, E_w the weighted mean over events, and
m₂ = E_w[tanh²(kAa/2)] > 0. For every t_ref,

    ( G_L1(θ) − G_L1(θ*) ) / M  ≥  2k m₂ e^{−2k²σ²}  −  g(0) η² E_w[a²]/σ².

So the wrong motion is strictly preferred whenever the right side is positive, in particular for η = 0, and for every
η in a neighbourhood of 0.

*Proof.* (1) The flow of θ' = −kA sin θ over time a is the Möbius map z ↦ (z+r)/(1+rz) of the unit circle, r = tanh(kAa/2). It pushes the
uniform law to the Poisson kernel, whose n-th Fourier coefficient is rⁿ. So the y-marginal of I is
R(y) = (Mk/2π)[1 + 2Σ_n E_w[rⁿ] e^{−n²k²σ²/2} cos(nky)].
(2) ∫|∂_y I| ≥ ∫|R'| ≥ |∫R' sin(2ky)dy| = 2k|∫R cos(2ky)dy| = 2kM m₂ e^{−2k²σ²}.
(3) ∫|∂_x I| ≥ TV of the x-marginal f(x) = M E_w g(x−ηa), which is ≥ 2f(0) ≥ 2M g(0)(1 − η²E_w[a²]/2σ²), using e^{−u} ≥ 1−u.
Add (2) and (3). ∎

Check (σ = 1, quadrature over six reference times). The bound held in every case.

| k | A (px/window) | η | G gain at the worst t_ref | mean gain | ATS loss increase (nats) |
|---|---|---|---|---|---|
| 0.5 | 8 | 0 | +19.7% | +30.6% | 0.154 |
| 0.5 | 8 | 1 | +17.7% | +28.4% | 0.186 |
| 0.5 | 20 | 1.5 | +48% | +54% | 0.422 |
| 0.126 (50 px period) | 5 | 0 | +0.2% | +1.3% | 0.008 |
| 0.126 | 40 | 0 | +13.5% | +20.7% | 0.317 |

The wrong flow clumps events at the sinks of the field (earlier events) and at its sources (later events), so each
reference sees dotted edges. Dots have more gradient per event than a line.

### C.3 Proposition C2 (wrong **normal** motion: merging and scattering parallel edges)
Truth: static edges at x = ±σ, equal density. Candidate: v = (−A sin(kx), 0) with S = π/k ≥ 6σ. As A → ∞, for a.e. t_ref the
events before t_ref merge at x = 0 and those after it move to x = ±S. Then

    lim G(θ) ≥ 2M[g(0) − 2g(S/2)] ≥ 0.977 · 2M g(0),     while   G(θ*) = 2M · g(σ) = 0.607 · 2M g(0).

*Proof.* The limit image is Σ_i w_i g(x−x_i) on three lines at spacing S with Σ_i w_i = M. TV ≥ 2Σ(values at the lines) − 2Σ(values at the
midpoints) ≥ 2M g(0) − 4M g(S/2), and g(3σ) = 0.0111 g(0). For the truth, two unit Gaussians at distance 2σ have a flat-topped single
maximum at the centre, of height M g(σ). For every A the events stay in [−S, S], so G ≥ 2 max f ≥ cM with c > 0 independent of A and t_ref; bounded convergence
covers E[1/G]. ∎

Check (S = 6σ), relative to the bound 2Mg(0), averaged over t_ref: truth E[1/G] = 1.649; A = 50 gives 1.258; A = 1000 gives 1.025. ATS loss
increases by 0.81 and 1.06 nats. For A = 5 to 20 px the focus is *worse* than at the truth (1.83, 2.16, 1.66), so this is a **distant**
better optimum behind a barrier. C1 has no such barrier for η = 0.

### C.4 An exact flat direction
By B2(i), splitting one straight edge into any number of well-separated parallel edges leaves G unchanged. By contrast, a coherent wrong
velocity on a single straight edge smears it and *is* penalised.

**Does ATS avoid this?** Yes in the population, by Theorem A: each construction changes the transported density, so KL > 0
strictly. The table gives the size. It is small for small errors.

**Plain sentence.** The gradient focus prefers dotted or merged edges to correctly aligned ones, so its best motion is not the true
motion, even with unlimited clean data.

**Competitors.** Variance, entropy and Poisson also strictly gain from tangential clumping (strict convexity: ∫φ(gR) increases for
non-constant R by Jensen in y). So this is a property of sharpness losses in general, not only of MPCM.

**Limits and what a reviewer will say.**
* C0 and C1 with η = 0 are tangential errors, where flow is weakly identified for everyone. ATS penalises them; still, use C2 or η ≠ 0 as the headline.
* The full MPCM loss adds TV and 32-neighbour averaging. Nothing here is proved for that total loss. Its smoothing makes short-period
  fields (C.2 rows 1–3) hard to represent, and the gain for a 50 px period at 5 px amplitude is only 1.3%.
* The published prior is straight trajectories (K = 1) and C1 uses an ODE flow. C0 covers any motion, including p + t c(p) without
  crossings, with strict preference wherever R is non-constant.

---

## D. Stochastic optimisation

### D.1 Theorem D1 (ATS: anchor subsampling is exactly unbiased)
Fix the events E and the noise. Let ℓ_i(θ) be anchor i's negative log score using **all** sources, L = (1/N)Σℓ_i, and let A be a uniform M-subset
drawn without replacement. Let L_A = (1/M)Σ_{i∈A} ℓ_i. Then for every θ where the ℓ_i are differentiable:

    E L_A = L,    Var L_A = (1 − M/N) s²/M,    s² = Σ(ℓ_i − L)²/(N−1),
    E ∇L_A = ∇L,  tr Cov ∇L_A = (1 − M/N)(1/M) · Σ‖∇ℓ_i − ∇L‖²/(N−1).

*Proof.* The standard mean and variance of a simple random sample, applied to numbers and to vectors; E and ∇ commute because the sum is finite. ∎

* **All source velocities keep their gradient.** With r_ij = x̃_i − x_j − v_j(t_i−t_j) and π_ij = K_ij/(ε' + Σ_k K_ik),
  ∂log ρ̂_i/∂v_j = π_ij (t_i−t_j) r_ij/h². So one anchor sends gradient to every neighbour j. In the check, 10% of anchors gave
  gradient to 98% of events.
* Check: variance 1.72e-3 measured against 1.74e-3 predicted; the squared error of the averaged gradient was 7.8e-9 against 8.5e-9 expected from noise.
* Fresh smoothing noise gives an unbiased estimate of the noise-averaged loss. **Source** jitter sits inside the log, so the target is
  E_u[log(·)], not log E_u[·]. It is still a fixed target, but not exactly the population score. `det_sources` removes it.
* **Batching.** Rows from different windows do not interact, so L = Σ_b (N_b/N) L_b. Gradient accumulation is exact if chunk means are
  weighted by their anchor counts. Drawing anchors from the pooled batch gives the *event-weighted* mean over windows.
* **Source subsampling is not unbiased.** For a uniform subset of the sources with a normalised average, Jensen gives E log(ε+ρ̂_sub) ≤ log(ε+ρ̂), so the
  loss is biased **up**. Check: 8.404, 8.469, 8.771, 10.162 for source fractions 1, 0.3, 0.1, 0.03.
* The 3h cut makes the loss discontinuous; autograd ignores the jumps of relative size e^{−4.5} = 1.1%.

### D.2 Proposition D2 (what `detach_origin` optimises)
With v_j = c(p_j) and p_j + t_j c(p_j) = x_j, the exact derivative is dv_j/dθ = (I + t_j∇c)^{-1}∂_θc(p_j). The detached update
uses D(θ) = Σ_j (∂_θc(p_j))ᵀ ∂L/∂v_j.
* D is not the gradient of L, and in general not the gradient of any function; no descent guarantee is claimed.
* Subsampling is unbiased for D, by D1 applied to ∂L/∂v_j.
* **Under (S), with ε = 0 and matched full-Gaussian kernels, the truth is a zero of D in the population.** *Proof.* At the truth q^h = p^h. For any perturbation of the source maps,
  δS = ∫π∫(p^h/q^h)δq^h = ∫π∫δq^h = 0 because total mass is fixed. This holds for arbitrary per-source velocity perturbations, so
  ∂L/∂v = 0 for each source in the population sense. ∎ This proves the point left open in `rethink_math2.md` §4. The converse
  (every zero of D is good) is not claimed.

### D.3 Theorem D3 (1/mean|∇IWE| is changed by subsampling and by batch splitting)
Let G(E) be the mean over pixels of ‖Sobel I_E‖₁, and let a random subset keep each event with probability r.
* (i) **Scale.** Duplicating every event c times multiplies G by c and the loss by 1/c. Keeping a fraction r multiplies the focus loss by
  roughly 1/r, so against a fixed λ·TV the effective regularisation weight becomes rλ. ATS, a mean of log scores with normalised
  density, does not change scale with the event count.
* (ii) **Shape.** E[G(sub)] ≥ r G(E), by convexity of the norm and E I_sub = r I. It is strict whenever the subsampled gradient at some pixel takes both signs
  with positive probability.
* (iii) **Reciprocal.** Ĝ = G(sub)/r satisfies E[1/Ĝ] ≥ 1/E[Ĝ].
* (iv) **The net sign is not universal**, because (ii) lowers and (iii) raises the expected loss relative to 1/G.
  *Raises:* events further apart than the kernel support, independent (Bernoulli) thinning. Then Ĝ is proportional to the number of
  kept events, E Ĝ = G, and E[1/Ĝ] > 1/G strictly. *Lowers:* a dense aligned edge with a fixed-size subset. There (ii) dominates, because Ĝ
  averages many pixels and has small relative variance. Measured below.
* (v) **The landscape flattens.** As the kept events become sparse (r → 0) they become isolated, and G(sub)/(number kept) → C_k for *every* motion that keeps
  them in frame. Alignment is then invisible.
* (vi) **Batch splitting.** For windows b = 1..B with Ḡ = mean G_b: 1/Ḡ ≤ (1/B)Σ 1/G_b, with equality iff all G_b are equal (AM–HM). **Splitting
  always raises the loss.** The gradient of window b is −∇G_b/(BḠ²) jointly and −∇G_b/(BG_b²) when split, so the relative weight of a window
  changes by (Ḡ/G_b)², depending on which other windows share its batch.

*Proof of (v).* Precisely: let the kept number n satisfy n·(kernel-support area)·(sup of the warped event density) → 0. Then the expected fraction of kept
events with a neighbour inside the kernel support tends to 0. Isolated events contribute exactly C_k each and the others at most C_k. The rest is proved inline. ∎

Check with the repo's IWE code, moving edges, fixed-size subsets:

| fraction kept r | 1 | 0.3 | 0.1 | 0.03 | 0.01 | 0.003 |
|---|---|---|---|---|---|---|
| E[1/Ĝ]·G at the truth | 1 | 0.98 | 0.96 | 0.91 | 0.85 | 0.74 |
| E[1/Ĝ]·G at zero motion | 1 | 0.92 | 0.81 | 0.63 | 0.46 | 0.31 |
| loss(zero motion)/loss(truth) | 2.63 | 2.46 | 2.21 | 1.82 | 1.42 | 1.09 |

Splitting two windows, one a 5× weaker: 32.0e-3 jointly against 81.0e-3 split; gradient weights change by 0.32 and 20.2.

**What MPCM does have.** One random t_ref per step is an unbiased estimate of E_{t_ref}[1/G], and its gradient is unbiased. Do not claim otherwise. A
minibatch is a different loss at each batch size, but each is a legitimate loss.

**Plain sentence.** ATS can score a random subset of events and still follow the true gradient on average; the IWE focus cannot drop events or split
a batch without changing what it optimises.

**Competitors.** IWE energy is quadratic: under thinning E I_sub² = r²I² + r(1−r)Σk², so the bias is a constant plus border and pixelisation effects, and it can be
corrected. Entropy and Poisson are biased by Jensen. The non-additivity across windows comes from the reciprocal, not from the IWE.

**Limits.** Full-source sums remain necessary, so the saving is in anchors only. Whether the MPCM bias matters at DSEC densities (r near 1) is an empirical question.

---

## E. Robustness: price of violating the model

### E.1 Theorem E1 (master inequality)
No stationarity and no contamination model. Let P_t be the law of *all* observed anchors (smoothed), Q^θ_t the smoothed transported
mixture of all observed sources, and Q* = Q^{θ*}. For every θ,

    S(θ) − S(θ*) = ∫π[ KL(P_t‖Q*_t) − KL(P_t‖Q^θ_t) ] ≤ Γ := ∫π KL(P_t‖Q*_t) dt.

If S(θ) ≥ S(θ*) then ∫π TV(P_t, Q^θ_t) dt ≤ √(Γ/2). *Proof.* A.1(i), KL ≥ 0, Pinsker and Jensen. ∎

With a floor, replace Γ by Γ + √(Γ/2) + log(1+δ_ε(P)): the pointwise ratio (ε+P)/(ε+Q*) is ≤ P/Q* where P ≥ Q* and ≤ 1
elsewhere, and ∫P(log Q*/P)₊ ≤ TV.

### E.2 Bounds on Γ
* **(a) Changing firing rates.** For w constant, Γ ≤ ∫π KL(ν*_t ‖ ∫πν*_s ds) dt = I(t; Y*), the mutual information between event time and true
  trajectory label. *Proof.* Data processing for T_{0→t} and for smoothing. ∎ This is attained as h → 0: a static truth whose activity drifts sideways loses to
  the motion that follows the activity. In the check it lost by 0.144 nats = I(t;Y*). No events-only alignment loss avoids this example.
* **(b) Small position errors** (quantisation, calibration, slight non-constant velocity). KL(p*G_h ‖ q*G_h) ≤ W₂²(p,q)/(2h²). *Proof.* Joint
  convexity along the optimal coupling and KL(N(a,h²I)‖N(b,h²I)) = |a−b|²/2h². ∎ Independent uniform pixel rounding of source and anchor
  gives at most 1/(6h²) nats: 0.17 at h = 1 and 0.01 at h = 4. The bound is loose at h = 1.
* **(c) A fraction β (the same at all times) of unmodelled events**, P_t = (1−β)p^h_t + βr^h_t with the clean part satisfying (S). By joint convexity
  Γ ≤ β ∫π KL(r^h_t ‖ r̄^h_t) dt, with r̄_t the contamination transported by the truth.
  * Uniform noise that stays uniform under transport costs **zero**.
  * Static hot pixels under a true speed v cost about β log(|v|/(4.1h)) when |v| ≫ h.
* **(d) Universal bound with the floor**, for arbitrary contamination with constant β:

      ∫π∫P log( (ε+P)/(ε+Q*) ) ≤ β[ 1 + log(1 + β/(2πh²ε)) ].

  *Proof.* Q* ≥ (1−β)p^h, so (ε+P)/(ε+Q*) ≤ 1 + βr^h/(ε+(1−β)p^h). Use log(1+u) ≤ u on the clean part of P, giving at most β, and
  r^h ≤ 1/(2πh²) on the contaminated part. ∎ The excess S(θ)−S(θ*) is at most this plus log(1+δ_ε(P)).

**Conclusion for the clean scene.** If θ beats the truth under (c) with ε = 0, Γ ≤ βC, then the clean densities satisfy
∫π TV(p^h_t, q_clean^{θ,h}_t) ≤ (√(βC/2) + β)/(1−β).
*Proof.* TV(P,Q^θ) ≥ (1−β)TV(p,q_clean) − β. ∎

### E.3 When it is vacuous
* The TV bound says nothing once √(βC/2) + β ≥ 1−β. For C = 5 this is β ≈ 0.17.
* With DSEC numbers (ε = 3.3e-8 per px², h = 1), bound (d) is 0.12 nats at β = 1% and 0.67 nats at β = 5%. The measured flow signal in our
  notes is about 0.25 nats. **So (d) is useless above roughly β = 2%.** The structured hot-pixel bound (30 px motion, h = 1) is about 2β nats: 0.10 at 5%.
* Check, 1-D hot pixels, excess at the truth: 0.014, 0.079, 0.164, 0.532 nats for β = 1, 5, 10, 30%; bound (d) gave 0.061, 0.384, 0.838, 2.84.
* The conclusion concerns *densities*, not end-point error. Turning it into EPE needs identifiability with a modulus, which we do not have.
* **Local breakdown is zero.** A dense field can assign zero motion just around a hot pixel at almost no cost to the rest of the scene. The theorem protects motions whose clean margin
  exceeds βC, typically low-dimensional ones.

**Plain sentence.** Unmodelled events can only mislead the score by an amount proportional to their fraction times a logarithm.

**Competitors.** IWE energy: a hot pixel holding βN events contributes β²N²/(4πσ²) at zero motion, against N²/(2√πσL) for all edges. It alone wins at
β ≈ √(2√π σ/L), about 2.7% for L = 5000 and σ = 1 with a single hot pixel. For the L1 focus the influence is linear and bounded: at
most a factor 2 in per-event reward. **So ATS has no robustness advantage over MPCM that we can prove.** Do not claim one.

---

## F. Properties specific to the anchored score

### F.1 Theorem F1 (exposure-corrected score: proper although content enters and leaves the frame)
**Assumptions.** Ω is the frame, bounded and open. Events form a Poisson process with intensity λ_t(x), zero outside Ω. Motions are C¹ diffeomorphic cocycles of ℝ².
w ≡ 1 on [0,1] (the default τ = 1). Let e_θ(y) = ∫₀¹1[T_{0→s}y ∈ Ω]ds be the visible time of trajectory y.
**No stationarity of p_t is needed.** Define

    λ̂^θ_t(x) = 1_Ω(x) · (1/e_θ(T_{t→0}x)) ∫₀¹ λ_s(T_{t→s}x) |det DT_{t→s}(x)| ds,
    S^exp_h(θ) = (1/Λ) ∬ (λ_t*G_h) log(λ̂^θ_t*G_h) dx dt,   Λ = ∬λ.

**Statement.** For every θ and h ≥ 0 (for h = 0 assume the integrals are finite): ∬λ̂^θ = Λ, hence S^exp_h(θ) ≤ (1/Λ)∬(λ*G_h)log(λ*G_h), with
equality iff λ̂^θ = λ a.e., i.e. iff each trajectory's rate is constant while it is visible. If the true scene has rates
λ_t(T*_{0→t}y)|det DT*_{0→t}| = m(y)1[visible], the truth is optimal **at every h**.

*Proof.* In label coordinates put ν_s(y) = λ_s(T_{0→s}y)|det DT_{0→s}(y)|, which vanishes when y is not visible at s. Changing variables x = T_{0→t}y,

    ∬λ̂ dx dt = ∫dy ∫dt 1[vis_t(y)] (1/e(y)) ∫ν_s(y)ds = ∫dy ∫ν_s(y)ds = Λ.

λ̂/Λ and λ/Λ are therefore both probability densities on space × time, and smoothing in x preserves this. Gibbs' inequality and
injectivity of smoothing finish the proof. The equality condition is λ̂ = λ, i.e. ν_t(y) = e(y)^{-1}∫ν_s ds while visible. ∎

The mass is conserved only *jointly* over time, not at each t. With counts n_s as in the code (e replaced by ∫n_s 1[vis_s]ds and the
result multiplied by n_t) the same proof gives mass Λ. The truth is then optimal when all rates share a common time factor n_t. With uniform time
weights it is optimal under the constant-rate condition above, even if n_t varies because the content changes.

**The code does not implement this at h > 0.** `visible_fraction` divides by the exposure of the **smoothed anchor**, outside the convolution. The theorem needs the
exposure of each **source's** trajectory inside the sum:

    ρ̂(x̃_i) = Σ_j K_h(x̃_i − T_{t_j→t_i}x_j) · 1_Ω(T_{t_j→t_i}x_j) / e(trajectory of j).

Check, 1-D: frame 60 px, true speed 15 px/window (a severe case), four random scenes, best speed on an integer grid from 0 to 30:

| h | no correction | anchor-side (as coded; no ε floor) | source-side (theorem) |
|---|---|---|---|
| 1 | 15, 15, 15, 15 | 15, 15, 15, 15 | 15, 15, 15, 15 |
| 2 | 13, 0, 1, 0 | **0, 0, 0, 0** | 15, 15, 15, 15 |
| 4 | 2, 0, 2, 0 | **0, 0, 0, 0** | 15, 15, 15, 15 |

Total mass was 1.000 for source-side translations at every h. The anchor-side mass was up to 16 at h = 1 and 150 at h = 3, because anchors smoothed out
of the frame are divided by the clamp 1e-3. This is a **toy** with 25% of the content leaving. On DSEC the affected share is much smaller,
and `anchor_margin` hides part of it.
Both DSEC configs use `anchor_margin: 6`. Rerunning the toy with a 6 px margin (`ef4.py`), the truth being 15 in every row:

| h | anchor-side + margin 6 (as configured) | source-side + margin 6 |
|---|---|---|
| 1 | 15, 15, 15, 15 | 15, 15, 15, 15 |
| 2 | 15, 15, 17, 15 | 15, 15, 17, 15 |
| 4 | **0, 0, 0, 0** | **24, 25, 30, 12** |

So the margin repairs small h but not h = 4, and it breaks the otherwise exact source-side version, as F.3(b) predicts.
The recommended form is source-side exposure with **no** margin. But training starts at h = 4, so it should be tested.

*Second issue: the exposure is detached.* The proper score is stationary at the truth only when both terms are differentiated:
E∂log ρ̂_num = E∂log e. Dropping ∂log e leaves a pull towards motions with longer visibility, i.e. slower ones. In the check it was −0.0045 nats per
px/window, close to −1/(3·frame width), so it is negligible for a global translation at 640 px. It concentrates at the border.

**Competitors.** IWE losses drop or pad out-of-frame events. We know of no reference-frame loss with a matching statement [CHECK ST-PPP padding].

**Limits.** Needs τ covering the whole window. Occlusion inside the frame is not modelled. The floor adds Prop. A.2's bias.

### F.2 Theorem F2 (entropy loss = anchored loss + mean log-Jacobian; anchored loss = label–time information)
**Assumptions.** w ≡ 1, C¹ diffeomorphic cocycle motions, p_t with finite differential entropy. Let Y = T^θ_{t→0}(x) for a random event (x,t), and let
S_0 be the score at h = 0.

    −S_0(θ) = E_t H(p_t) + I_θ(t; Y),
    H(T^θ_{t→t_ref}(x)) = −S_0(θ) + E log|det DT^θ_{t→t_ref}(x)|   for every t_ref.

*Proof.* First line: q_t = (T_{0→t})_#ν̄ with ν̄ = ∫πν_s, and KL is invariant under bijections, so ∫π KL(p_t‖q_t) = ∫π KL(ν_t‖ν̄) = I(t;Y). Second line:
let Y' be the warped position at t_ref. H(Y') = H(Y'|t) + I(t;Y'), with H(Y'|t) = H(p_t) + E log|det DT_{t→t_ref}|, and I(t;Y') = I(t;Y) by bijection invariance. ∎

* **Meaning.** The anchored score asks that *which trajectory fires* be independent of *when*. That is invariant to relabelling
  trajectories, so the score has no reference time.
* The entropy loss differs by exactly the mean log-Jacobian, which tends to −∞ under contraction: that term *is* event collapse. This upgrades
  THEORY.md Thm 7 from a Taylor expansion to an identity at h = 0.
* At finite h it becomes an inequality: ∫π KL(p^h_t‖q^h_t) ≤ I_θ(t;Y).

**Prior art.** Groupwise registration by entropy (congealing) and by mutual information use related quantities [CHECK]. The identity is short; the claim is
its use to explain collapse, not the information theory.

**Plain sentence.** The usual entropy loss is our loss plus a term that pays for shrinking the image.

### F.3 Theorem F3 (label-free comparison of two motions, globally and locally)
**Setup.** Split events at random into sources and M held-out anchors. θ₁ and θ₂ must be fixed without looking at the held-out anchors. Let
D_i = ℓ_i(θ₁) − ℓ_i(θ₂) be the difference of held-out log scores and B = log(1 + 1/(2πh²ε)).

**(a) Global.** Conditionally on the sources the D_i are i.i.d. with |D_i| ≤ B, and

    P( |mean D − E D| ≥ s ) ≤ 2 exp( −M s²/(2B²) ).

For ε = 0 and h fixed, E D = ∫π[KL(p^h‖q̂₂^h) − KL(p^h‖q̂₁^h)]: the motion whose predictive density is closer in KL wins. *Proof.* Each log score lies
in [log ε, log(ε+1/(2πh²))]; Hoeffding. ∎ The floored score lets a motion beat the truth by at most log(1+δ_ε), in the many-source limit.
For ε = 0 use the law of large numbers with the envelope of A.4.

**(b) Local: the naive claim is FALSE.** Averaging D_i over the anchors in a region A does not rank motions correctly. *Counterexample.* p uniform on [0,1],
A = [0,½], q = 1.5 on A and 0.5 elsewhere: E[log q; A] = ½ log 1.5 > 0 = E[log p; A]. A motion that **imports mass into A** wins although it is wrong.

**(c) Corrected local score.** For any region A in raw sensor coordinates,

    S_A(θ) = ∫π ∫_A [ p^h log q^{θ,h} − q^{θ,h} ] dx dt

is maximised iff q^{θ,h} = p^h a.e. on A × [0,1] (when such a θ exists). *Proof.* S_A(p) − S_A(θ) = ∫∫_A [p log(p/q) − p + q] ≥ 0, with integrand zero iff p = q. ∎ The extra term is the
predicted mass inside A. It is computable without labels: the average over sources of the Gaussian mass their transported copies put in A.
The law of large numbers holds as in (a).

This is a Poisson-type likelihood restricted to A; related to censored and threshold-weighted likelihood scores (Diks–Panchenko–van Dijk
2011; Gneiting–Ranjan 2011) [CHECK].

**Consequence for the code.** `anchor_margin` keeps anchors in an inner region without the mass term. Its comment "stays proper" is wrong in general, by (b).
The effect is a preference for flow that pushes mass from the border into the interior.

**Plain sentence.** Two candidate flows can be compared on held-out events without ground truth, over the whole frame directly, and over a patch only after subtracting
the predicted event mass in it.

**Competitors.** An IWE score of a patch depends on which events were warped into it, so the two hypotheses are judged on different events; and its global optimum is not the truth
(B, C). A normalised held-out likelihood of the raw events does not come with it.

**Limits.** Hoeffding is conservative: B = 15.4 at DSEC settings, so a 0.05-nat margin at 95% needs M ≈ 7.0e5. Use a paired
standard error in practice. Events are not independent within a pixel, so use block bootstrap. Better score means closer density, not lower EPE.

---

## G. Prior art and what is new
* **Anchoring** (evaluating a moving mixture at fixed data) is the CPD / EM-ICP construction. **Leave-one-out log score with a kernel density** is likelihood cross-validation.
  **Matched smoothing of both sides** is the spread-divergence idea (Zhang et al., ICML 2020 [CHECK]). **Point-process likelihood for
  aligned events** is ST-PPP. None of these should be claimed.
* **To our knowledge new for event alignment:** the exact tie set (A.1 iv), fixed-bandwidth consistency (A.4), the headroom dichotomy (B), the explicit
  failure of the gradient focus (C), the exposure theorem (F.1), and the entropy identity as the explanation of collapse (F.2). A targeted literature search is still owed [CHECK].

## H. Corrections to existing notes
1. **THEORY.md C1:** "Concentrating mass gains nothing" is false. At a single reference the gain is up to 2σ_tot/σ (B.2). Random reference and lost mass remove it.
2. **THEORY.md Thm 2** averages rewards F. It does not cover losses E[1/F], for which the pure zoom limit diverges.
3. **THEORY.md Prop. 5c**, "proper at every h", needs (S), ε = 0, matched kernels and no visibility division. The default code violates the last three slightly.
4. **THEORY.md Thm 5a** needs neither h → 0 nor ε_N → 0 once anchors are smoothed.
5. **THEORY.md Thm 5b, consequences:** sliding along a straight edge is a tie only if it preserves the line density (A.2). The O(1) constant hides the finite-h bias from changing firing rates (E.2a).
6. **ATTACK_SURFACE.md W7:** source subsampling gives an unbiased density but a biased log score (D.1).
7. **`ats.py`:** visibility is applied on the anchor side (F.1), and the `anchor_margin` comment is wrong (F.3b).

## I. Weakest steps, in the order a reviewer would attack them
1. Stationarity (S). It is the assumption that does the work in A, and real firing rates break it.
2. C concerns the focus term alone, not focus + TV + KNN; its strongest barrier-free example is a tangential error.
3. Every positive result is about densities. No result converts score into end-point error.
4. Finite-sample behaviour is asymptotic only, with a proved small-N contraction bias.
5. E is vacuous for realistic contamination unless its structure is known.
