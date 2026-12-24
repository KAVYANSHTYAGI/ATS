# Lab notebook: every test, written down before it was run, and its outcome

Copied from the working notes on 24 December 2026. Paths under `atl_autoresearch/` or `/home/` refer to the original machine.
Add new entries at the end; never edit a threshold after seeing its result.

## Protocol parity: what makes the comparison fair (written 2026-12-17, before any full-run result)

Goal: the best ATS score we can honestly get, reported at the same protocol level as the other event-flow papers.
Tuning ATS is allowed and expected. What is not allowed is an advantage the baseline did not get, or a number
measured on data we also selected on.

## Same for both losses (already true, enforced by the shared Trainer)
Network (U-Net, 15 bins), polynomial K=1 prior, optimiser (Adam 1e-4), batch size, epochs / steps, training data and
window rule, loss-event cap (200k events), validation sequences. Only `loss.name` and the loss's own knobs differ.
The speed changes (RAM cache, threaded prefetch, GPU subsample) are in the shared trainer, give both losses the
identical data and loss, and are speed-only (tests: `tests/test_ram_cache.py`). Streams are not bit-identical to
earlier arms, as before (GPU atomics already made runs non-reproducible bitwise).

## Rules
1. **Selection split != reporting split.** Arms are chosen on 2 local validation sequences (24 windows; seed sd ~1.3 px
   at 1500 steps, so picking the best of ~11 arms has a winner's curse). The headline number must come from the DSEC
   benchmark test server, with ONE submission of a frozen config. A local-validation number is reported as such and
   is never compared with the published 3.20 as if it were the same measurement.
   - The apples-to-apples internal comparison is ATS vs our own retrained MPCM on the same split and compute.
   - Status: the test split is NOT downloaded yet and `download_dsec.sh` has no test path. Needed before any claim.
2. **Tuning budget is disclosed and balanced.** ATS gets its arms in `research.md` (11 arms x 2 seeds). The baseline is run
   with its authors' published recipe, plus a small equal-effort sweep of its own knobs (lr in {5e-5, 1e-4, 2e-4}) so the
   baseline is not a single untuned point. Report both budgets in the paper.
3. **Compute is reported, not hidden.** "Matched" means same steps and data. Arms that cost more per step
   (`draws_2`, `anchors_120k`) are labelled, and s/step and peak memory are reported for every method.
4. **Seeds.** Seed sd is large. A claim needs >= 3 seeds of the frozen config (proxy) and the full-run pair repeated
   once if time allows. Report mean +- sd, never the best seed.
5. **No test-set peeking.** No hyperparameter is changed after a test submission. One submission per method.
6. **Gates.** Thresholds in `loop.py` (S1 0.8x, S2 keep-threshold, S3 +0.10, BEAT <= 3.10, MATCHED <= 3.30) are not
   edited after seeing results. Allowed tweaks to the method (the arms) are logged here with a date BEFORE the run.
   Note: the FINAL flag in `loop.py` currently compares a local-validation EPE with the published test number; until
   rule 1 is met it is only a screening signal, and a RETHINK/MATCHED/BEAT verdict from it is not a paper claim.

## Open items (in order)
- Fetch DSEC test sequences (events + timestamp CSVs) under the 45 GB disk guard; build the submission writer check.
- Baseline sweep (rule 2) once the arms finish.
- Re-estimate full-run time with the faster loader (see FULL-RUN BUDGET in PAPER_PLAN once measured).

---
## Amendment A1 (2026-12-17, written BEFORE the round-2 runs below; no round-2 result existed)
Findings that triggered it (from round 1, `loop_state.json`):
- Round 1 kept only `tv_0.003`: ATS proxy 9.95 -> 5.47 vs mpcm 5.76 (gates S1, S2 passed). Default ATS had **no smoothness
  term**; MotionPriorCMax's own loss already has `smooth_weight: 0.003` (same `charbonnier_tv`). So TV is NOT an ATS
  advantage: the weight was copied from the baseline, not tuned. Caveat to state in the paper: the baseline applies it to
  its LUT displacement-to-t_ref field, ours to the trajectory-coefficient grid (same function and weight, not the same field).
- The keep threshold (2.6 px) came from default-ATS seed noise (sd 1.3) and is far too loose for the TV configuration, so
  later round-1 arms (e.g. `anchors_120k`, 5.02 vs 5.47) could not be kept. Round-1 verdicts are NOT re-judged.
Round 2 (all numbers frozen now):
1. P0: mpcm and ATS+TV, seeds 0-3, on the final code path (RAM cache) -> one homogeneous table; sd of ATS+TV defines
   `thr2 = max(0.05, 2*sd)` for round-2 arms.
2. Round-2 arms stacked on ATS+TV, seeds 0-2, kept iff mean < best_mean - thr2 (greedy): anchors_120k (2x anchors cost),
   margin_0, draws_2 (2x cost), tau_0.5, anneal_none_h1. Cost-increasing arms are labelled in the paper.
3. Learning-rate grid, SAME for both methods: lr in {5.0e-5, 1.0e-4, 2.0e-4}, seeds 0-2; each method uses its own best lr
   (by mean EPE) in the full run. This gives the baseline the same tuning effort as ours.
4. Gate P (non-inferiority, before the day-long full runs): ATS_mean <= mpcm_mean + 0.30 px at each method's best lr,
   3 seeds. Also reported: per-seed paired differences and a Welch t statistic. P failing => RETHINK flag, no full run.
5. Full runs (S3) use each method's chosen lr; FINAL flag thresholds are unchanged. FINAL_STATUS is a *screening* result on
   local validation; a paper claim needs one DSEC test-server submission (test split now downloaded).

---
## Amendment A2 (2026-12-18 ~01:55, written BEFORE any step-scaling run; no 4500-step result exists)
Trigger: gate P failed (ATS+TV 6.279 vs mpcm 5.321 at 1500 steps, `RETHINK.flag`). `rethink_diagnosis.md` names two
candidate causes that predict the same 1500-step outcome: A_snr (the single-sample score has too little gradient SNR) and
A_budget (1500 steps is too short for a low-SNR objective; the real run is ~350k steps). Gate P is NOT edited or
re-judged. A2 adds a diagnostic that separates the two causes, and a rule for what it triggers.
Runs (diagnostic, seeds 0-2, same proxy data, same trainer, ONLY the step count changes; lr constant):
- `SC4500_ats`: ATS+TV (`loss.tv_weight=0.003`, `lr=5.0e-5`, the lr chosen by the grid), 4500 steps.
- `SC4500_mpcm`: mpcm at its chosen lr (1.0e-4, config default), 4500 steps.
gap1500 = 6.279 - 5.321 = 0.958 (existing numbers). gap4500 = mean(SC4500_ats) - mean(SC4500_mpcm).
Decision rule (frozen now):
- gap4500 <= 0.30  -> A_budget supported; gate P' (same 0.30 margin, same non-inferiority form, 4500-step budget) PASSES;
  the full matched-compute runs may start. The paper reports both P (failed at 1500) and P' (passed at 4500).
- 0.30 < gap4500 < 0.80 -> gap is shrinking with budget but not closed: NO full run; implement the variance-reduction
  candidate recommended by the Opus audit (`rethink_math.md`) and test it at 1500 and 4500 steps under its own gates.
- gap4500 >= 0.80 -> A_budget not supported; the gap does not close with 3x steps; a method-level change is required,
  same route as above.
Caveat to report: with 400 training windows, 4500 steps = ~79 epochs, so overfitting of the proxy train set affects
both methods equally but is not the 350k-step regime; P' is still a proxy, not a test-server result.

---
## Amendment A3 (2026-12-18 02:44, written BEFORE any run of the arm; queued behind A2)
Source: Opus math audit `rethink_math.md` (no bug in AnchoredExact; at init, anchor smoothing offset ~51-72% and anchor
subsampling ~14-24% and source jitter ~5-19% of within-batch gradient variance; flow signal unchanged by the fix:
landscape within 5e-4 nats, argmax s=1 in 8/8 windows; MEASURED ONLY at the init network and with no EPE result).
Method change (a new arm, NOT a knob change of the old one; flag `det_sources`, default off, 4 unit tests pass):
`loss.n_anchors=null` (every event is an anchor) + `loss.det_sources=true` (no source jitter; kernel width
hk = sqrt(h^2 + 1/12) for sources and anchor smoothing). Stacked on ATS+TV at lr 5.0e-5. Costs more per step (audit
timing ratio ~1.7x at h=1, 2.8x at h=4; shared GPU, to be re-measured): reported as sec/run, labelled in the paper.
Run: seeds 0-2, 1500 steps, name `A3_dense_det`. Pre-registered verdicts (frozen now):
- G_A3 PASS iff mean EPE <= 5.621 (= mpcm best-lr mean 5.321 + the unchanged 0.30 margin) AND no seed EPE >= 8.0.
  PASS => the full matched-compute runs may start (screening verdict only; same caveats as gate P).
- Otherwise FAIL => estimator noise is not sufficient to explain gate P; next candidate is C5 (MPCM warm start / hybrid
  reference-frame term) or A_budget/objective route, again with gates written first.
- Reported either way, no gate: per-seed EPE, seed sd, number of seeds >= 8, sec/run, event/free EPE split.
Both A2 and A3 results are reported in the paper regardless of outcome. Thresholds are not edited after the results.

---
## Amendment A4 (2026-12-18 05:42, written BEFORE the run; A3 result known and frozen)
A3 result (`a3_result.json`): A3_dense_det 1500 steps = 5.202 / 5.306 / 5.470, mean 5.326, sd 0.135, no seed >= 8 ->
G_A3 PASS (threshold 5.621). A2 had shown that a 1500-step pass can be misleading (old ATS: 1500 steps ok-ish, 4500 steps
mean 10.07 with divergence). Before spending days on the full runs, a stability check at the 4500-step budget:
Run `A4_dense_det_4500`: same overrides as A3 (tv 0.003, lr 5.0e-5, n_anchors=null, det_sources=true), 4500 steps,
seeds 0-2. Reference: mpcm at 4500 steps (A2) = 4.399 / 4.989 / 4.404, mean 4.597.
G_A4 PASS iff mean EPE <= 4.597 + 0.30 = 4.897 AND no seed >= 8.0.
- PASS => launch the full matched-compute runs (`loop.run_s3`, each method at its chosen lr; ATS with the A3 overrides).
- FAIL => ATS still degrades with training length even with the lower-variance estimator: NO full run; next candidates
  (C6 polarity-split score, C5 MPCM warm start / hybrid term) get their own gates first.
Reported either way. The A3 pass is NOT a claim about the full run or the test server.

---
## Amendment A5 (2026-12-18 07:02, written BEFORE the run; A4 result known and frozen)
A4 result (`a4_result.json`): A3 arm at 4500 steps = 4.912 / 10.098 / 6.574, mean 7.195 -> G_A4 FAIL; no full run.
Evaluation-only check (`objective_check.py`, `rethink_objcheck.json`, ATS score of a field minus the zero-motion score,
dense det estimator, h=1, 24 val windows): GT flow +0.257; MPCM-trained net (SC4500_mpcm_s0, EPE 4.40) +0.246; ATS nets
A3 s0 +0.224, A4 s0 +0.236, A4 s2 +0.215; failed ATS runs A4 s1 +0.097, SC4500_ats s1 +0.028. => the objective is NOT
exploited (no field beats the true flow, ordering follows EPE) and the MPCM solution is already ~96% of the GT optimum
under the ATS score; the failed ATS runs sit near the no-motion level, i.e. they did not optimise their own objective.
Failing assumption: ATS training from scratch does not reliably reach its optimum (optimisation / gradient SNR), not
misspecification. Round-1 `it11_warm_mpcm` (ATS fine-tune from an MPCM checkpoint, BEFORE tv was added): seed 0 4.957,
seed 1 34.03 (54 px on event-free pixels); the TV term was absent then.
Candidate C5 (hybrid, a different CLAIM from "ATS replaces MPCM": it is "ATS as a fine-tuning objective after a short
MPCM stage"; the paper must say so and count both stages' compute):
Run `A5_warm_dense_det`, seeds 0-2: init from `runs/auto/P0_mpcm_s{seed}/last.pt` (1500 MPCM steps, lr 1e-4; EPE
5.367 / 5.299 / 5.297), then 3000 ATS steps (dense, det_sources, tv 0.003, lr 5.0e-5, anneal h 4->1 over 30%, optimiser
state reset). Total 4500 steps, same data. Compute: 1500 x mpcm step + 3000 x ATS step ~ 0.72x of the 4500-step mpcm.
Reference (same total step count, same data, MPCM only): A2 `SC4500_mpcm` = 4.399 / 4.989 / 4.404, mean 4.597, sd 0.34.
Gates (frozen now):
- W1 (stability / non-inferiority): mean <= 4.597 + 0.30 = 4.897 AND no seed >= 8.0.
- W2 (value): mean <= 4.597 - 0.20 = 4.397. Only W2 supports saying ATS fine-tuning improves over MPCM at equal steps.
W1 fail => warm start does not rescue ATS training; next: lr/schedule stabilisation arm, own gates first.
W1 pass, W2 fail => no evidence of benefit; no full run on this basis.
W1 and W2 pass => candidate for full runs of a hybrid pipeline, with a matched control (MPCM trained the same total
steps) and a second confirmation at more seeds (>=5) BEFORE any full run. Reported either way.

### A5 result (recorded 08:02; gates above were not edited)
`a5_result.json`: A5_warm_dense_det = 13.320 / 4.481 / 4.516, mean 7.439, sd 5.09 -> W1 FAIL, W2 FAIL. Seeds 1 and 2 land at
4.48 / 4.52 (about MPCM-at-equal-steps 4.60, not below the W2 bar 4.397); seed 0 ends at 13.32 (event pixels 17.3).
Evaluation-only (`objective_check.py`): ATS score gain over zero motion of the MPCM start P0_mpcm_s0 = +0.229; after
3000 ATS steps A5 s0 = -0.014 (below no motion); A5 s1 = +0.242. So ATS descent can move a near-optimal net AWAY from its own
optimum: an optimisation/stability failure, not an exploit. TV term of the seed-0 field was ~22 vs ~2.8 (seed 1).
Status of A2-A5: budget (A2), estimator variance (A3 pass at 1500 / A4 fail at 4500), warm start (A5) each failed their gate.

---
## Amendment A6 (2026-12-18 08:49, written BEFORE any A6 run; A5 result known and frozen)
Finding (`rethink_math2.md` by the Opus auditor, independently re-measured by `verify_detach.py`, no training): the ATS
per-event velocity `PixelTrajectories.velocity` obtains the event's trajectory start p from 6 fixed-point iterations
p <- x - t c(p) and autograd differentiates THROUGH them. On rough fields (t |grad c| > 1) the iteration does not converge and
the gradient explodes while the forward score is unchanged: on P0_mpcm_s0 |g| = 2.0e5 vs 0.28 with the origin detached
(cos +0.06); on A5 s0 1.2e6 vs 0.16 (cos +0.16); on healthy nets ratio 1-4, cos 0.64-0.95 (A3 s0 0.64, A4 s1 -0.10). MPCM does
not use this code path (look-up table), which is why only ATS shows it. This is a gradient-correctness defect of our
implementation, not a hyper-parameter: it plausibly explains the seed-dependent collapses, the degradation with training
length (A2, A4) and the A5 s0 blow-up. NOT yet shown: that fixing it makes training converge (that is what A6 tests).
Fix (opt-in flag, default off, 3 unit tests pass; forward value identical): `detach_origin=true` = stop-gradient on p in
`velocity`. It is a biased-but-bounded surrogate (drops the implicit term (I + t grad c)^-1); equal to the exact gradient
where the field is smooth (toy cos >= 0.98). A Newton/implicit-derivative version is a later candidate, not part of A6.
All earlier rows stay in the TSV as logged (pre-fix); the paper reports both.
Runs (seeds 0-2, `--set detach_origin=true` added to the arm's overrides, everything else unchanged):
- A6a `A6a_scratch_detach_4500`: A3 recipe (tv 0.003, lr 5.0e-5, n_anchors=null, det_sources=true), 4500 steps.
  Gate G_A6a = G_A4: mean <= 4.897 (= mpcm 4500-step mean 4.597 + 0.30) AND no seed >= 8.0.
- A6b `A6b_warm_detach`: A5 recipe (init P0_mpcm_s{seed}/last.pt, 3000 ATS steps). Gates W1 (mean <= 4.897 and no seed >= 8)
  and W2 (mean <= 4.397) exactly as in A5.
Consequences (frozen): G_A6a pass => confirm with 5 seeds (seeds 0-4) and the matched lr grid for both methods BEFORE any
full run; G_A6a fail but A6b W1 pass => the fix stabilises fine-tuning only; both fail => the defect was not the (only)
cause and the next candidate is the implicit/Newton velocity or C6 (polarity split), with gates first. Reported either way.

### A6 result (recorded 2026-12-18 11:00; gates above were not edited)
`a6_result.json`: A6a_scratch_detach_4500 = 3.865 / 3.447 / 4.161, mean 3.824, sd 0.359, max 4.161 -> G_A6a PASS (<= 4.897, no seed >= 8).
A6b_warm_detach = 3.666 / 3.564 / 3.738, mean 3.656, sd 0.087 -> W1 PASS, W2 PASS (<= 4.397).
Reference MPCM at 4500 steps (A2, lr 1e-4 only, NOT retuned at 4500): 4.399 / 4.989 / 4.404, mean 4.597.
Caveats recorded now: (1) all seeds use the same 24 local val windows, proxy protocol, not the DSEC test server; (2) MPCM was tuned
for lr only at 1500 steps; (3) A6a/A6b change two things relative to earlier ATS (det_sources+dense anchors, detach_origin), A3 showed
the first alone passes at 1500 steps but fails at 4500; the ablation detach_origin alone is NOT run; (4) A6b is not a pure-ATS arm.

---
## Amendment A7 (2026-12-18 11:05, written BEFORE any A7 run; A6 result known and frozen)
Consequence of A6 (frozen in A6): confirm with 5 seeds and a matched lr grid for BOTH methods before any full run.
Recipe under test, "ATS-v2" = A6a recipe: tv_weight 0.003, n_anchors=null, det_sources=true, detach_origin=true, 4500 steps.
Baseline = MPCM default config, 4500 steps. Same data, same 24 val windows, same step count, same evaluator.
Runs (all resumable, `loop8.py`), in this order:
 A7a: ATS-v2 at lr 5.0e-5, seeds 3, 4 (seeds 0-2 exist from A6a).
 A7b: MPCM at default lr 1e-4, seeds 3, 4 (seeds 0-2 exist from A2).
 A7c: MPCM lr grid at 4500 steps, lr in {5e-5, 2e-4}, seeds 0-2 (1e-4 exists).
 A7d: ATS-v2 lr grid at 4500 steps, lr in {2.5e-5, 1e-4}, seeds 0-2 (5e-5 exists).
Gates (frozen now; thresholds will not be edited after seeing results):
 G7_confirm (5 seeds, default lrs): ATS-v2 mean(seeds 0-4) <= MPCM mean(seeds 0-4) - 0.20 AND no ATS-v2 seed >= 8.0.
   Welch t (one-sided direction, ATS better) is reported; t < 2.0 is flagged as weak evidence.
 G7_tuned (matched tuning): each method's best lr is the lr with the lowest mean over seeds 0-2 among its candidates (same rule
   for both, default lr included). Pass iff best ATS-v2 mean <= best MPCM mean - 0.20 AND no seed at ATS-v2's best lr >= 8.0.
   Selection uses the same val windows for both methods, so it is mildly optimistic for both equally; the paper's number must
   come from a test-server submission, not from this selection.
Consequences (frozen): G7_confirm AND G7_tuned pass => measure real step time at full scale, then full matched-compute runs
 (best lr per method), then one test-server submission (user uploads). Either fails => report "no reliable advantage at
 matched tuning on the proxy"; no full run on this basis; the next candidates are the ablation of detach_origin alone
 and the implicit/Newton velocity, with gates written first. Reported either way.
Estimated cost: ~2x26 + 2x45 + 6x45 + 6x26 min = ~9.5 h.

---
## Amendment A8 (2026-12-18 ~14:00, written BEFORE any full run; changes the A7 consequence by user instruction)
User instruction (this session): run our method for the FULL length, exactly the way the MotionPriorCMax paper computes.
Change to the A7 consequence: full runs start after the A7 lr grid finishes whatever G7_tuned says (it is still reported with
its verdict; a G7_tuned fail is stated next to the full-run result, not hidden). Frozen items otherwise unchanged.
Exactness audit of our "full" config vs the public MPCM config (comment in configs/dsec_mpcm.yaml; not re-verified against the
official repo this session):
 - Official: batch 7 per GPU x 2 GPUs = 14, 100 epochs. Ours: batch 7 on ONE GPU, no gradient accumulation -> effective batch 7,
   i.e. 2x the optimizer steps at half the batch. NOT identical. Fix (after A7 ends, default-off flag, unit test, applied to BOTH
   methods): gradient accumulation x2 so effective batch = 14 and 100 epochs = ~175k optimizer steps.
 - Same for both: data (41 train sequences, 24,551 windows), 15 bins, K=1 polynomial, Adam, loss-event cap 200k.
 - To do: check the official repo's lr schedule / augmentation / sequence list line by line; run the official checkpoint through
   our evaluator (reproduction gate: within 0.1 of 3.20 test-server, or flagged not reproduced).
Order: (1) A7 grid finishes (~20:30), (2) accumulation flag + test, (3) measure real step time, (4) full MPCM then full ATS-v2,
best lr per method from the A7 grid, seed 0, (5) test-server submission files, user uploads.

### A8 implementation note (2026-12-19, before launch)
Added to trainer (default off): `accum_steps` (micro-batches per optimizer step; BN stays per micro-batch of 7 = same as official 2-GPU DDP
with local BN), `resume` (model+optimizer+step+epoch, atomic last.pt). Smoke tests: accumulation 57 batches -> 28 updates; resume continued
step 56 -> 84. Measured full-mode ATS-v2 speed 0.67 s per optimizer step (2 micro-batches, 14 GB peak). Estimate: ATS-v2 175,300 steps ~ 33 h;
MPCM ~0.6 s per micro-batch -> ~58 h (from the earlier aborted run's 0.63 s/step). Both unverified until the logs show it.
Full runs (`loop9.py`): effective batch 14 (accum 2), 100 epochs, val every 2 epochs (for checkpoints only). REPORTED NUMBER = last epoch
(not best.pt, no selection on val). Order MPCM (lr 1e-4, official) then ATS-v2 (lr 5e-5 selected at 4500 steps in A7; not re-tuned for
175k steps). Seed 0. The old aborted runs/full/full_mpcm_s0 (batch 7, Dec 17) is left in place and not used.

---
## Amendment A8b (2026-12-19, written BEFORE the relaunch; supersedes the A8 batch/data assumptions; the first A8 MPCM launch was stopped after ~19 min, output kept in runs/full/_aborted_A8_acc2_mpcm_s0)
Line-by-line check against the official repo tub-rip/MotionPriorCMax (config/exe/flow_training/dsec.yaml, scripts/flow_training.py,
src/loader/dsec/loader.py, src/modules/trajectory_net.py), fetched 2026-12-19. Differences found in OUR earlier "full" setup:
 1. Batch: official DataLoader batch_size=14 on `--gpus 0 1` under PyTorch Lightning DDP -> 14 PER GPU = effective 28 (README: "two
    A6000 GPUs, with a batch size of 14"). Our config comment "7 x 2 GPUs = 14" was wrong (unverified claim). Fix: micro-batch 7 x accum 4 = 28.
 2. Training sequences: official TRAIN_SEQS = 24 named sequences (14,317 windows by the [::2][1:-1] image-timestamp rule); ours used 39
    (24,551 windows). Fix: the official 24. Val sequences identical (zurich_city_05_b, zurich_city_11_c).
 3. Loss events: official uses ALL events of the 100 ms window (median 986k, p90 2.4M, max 4.3M in the 24 sequences); ours capped the loss at
    200k (99% of windows capped) for BOTH methods in every proxy run. Measured full-mode cost: MPCM uncapped 0.64 s/micro-batch (12.8 GB), same
    as capped -> MPCM runs uncapped (exact). ATS-v2 uncapped OOMs at micro-batch 7 on the 32 GB card; at a 500k cap it runs at 0.6 s/micro-batch.
    So ATS-v2 uses a 500k loss-event cap (DISCLOSED: it sees fewer events than the baseline; this disadvantages ATS). All tuning was at 200k.
 4. Optimiser: official AdamW (default weight_decay 0.01), no gradient clipping, lr 1e-4, constant, 100 epochs, no augmentation (flip is
    unused by the loader), best-k checkpoints by val EPE on the two val sequences (so the official protocol selects on val). Ours: Adam, clip 10.
    Fix: AdamW wd 0.01 for both; MPCM grad_clip 0 (exact); ATS-v2 keeps grad_clip 10 (safeguard, disclosed).
 5. Not re-verified line by line (listed for the paper): voxel normalisation (mean_std), polarity-aware batching, loss border mask,
    interpolation_scheme mean, smooth_type on_flow_to_tref, UNet width/init (utils.initialize_weights), ours is the repo's matched UNet.
Runs (`loop9.py`, seed 0, restart-safe): MPCM lr 1e-4 (official) then ATS-v2 lr 5e-5 (selected at 4500 steps / batch 7 in A7, NOT re-tuned for
batch 28 or 51k steps; disclosed). 100 epochs = 14,317/28 = 511 steps x 100 = ~51k optimizer steps. Estimate ~36 h each (0.64 s x 4 x 51k/... =
204.5k micro-batches x ~0.64 s ~ 36 h), unverified until logged.
Reporting: BOTH the last-epoch checkpoint and the best-by-val checkpoint (official-style) are reported and labelled; the paper claim comes only
from a test-server submission with a frozen config. A second ATS lr (1e-4) would be a disclosed sensitivity run, never chosen using test results.

---
## Amendment A8c (2026-12-19, written BEFORE relaunch; supersedes the 500k ATS cap and micro-batch 7 of A8b)
User request: do not cap our own events; run exactly like the official protocol. Done by engineering, no change to the objective:
 - Network batch = 14 per forward (official per-GPU batch, so BatchNorm statistics are over 14 samples as in the official run), accum 2 -> effective 28.
 - New trainer option `loss_chunk` (default 0 = unchanged): the loss is evaluated one sample at a time and back-propagated into a detached copy of the
   network output, then the network is back-propagated once. Samples are independent in ATS (events only interact within their own window) and
   the pooled mean is recombined with event-count weights, so loss/gradient equal the whole-batch ones. Check (`chunk_check.py`, 4 uncapped samples,
   ATS-v2): loss 11.9599 vs 11.9592 (chunk 1) and 11.9599 (chunk 2); gradient cosine to the whole-batch gradient 0.995 / 0.996 against a run-to-run
   noise floor (whole vs whole, GPU atomics) of 0.9986. Residual difference: the TV regulariser is averaged per chunk and the chunks are weighted by
   event count, not sample count (disclosed, small).
 - ATS-v2 now uses ALL events in the loss (max_events=null), like MPCM. Measured: MPCM 1.27 s per batch-14 step; ATS-v2 ~3.5 s per batch-14 step.
   Estimates (unverified until logged): 102.3k forward steps -> MPCM ~36 h, ATS-v2 ~100 h. ATS-v2 runs FIRST (it is the long pole).
 - Everything else as A8b: official 24 sequences, AdamW wd 0.01, MPCM no clip, ATS-v2 clip 10, ATS lr 5e-5 (not re-tuned), seed 0, 100 epochs.
 - Early abort rule (written now, before any curve exists): checkpoints/val EPE every 2 epochs; if ATS-v2 val EPE is >= 8.0 at any
   evaluation after epoch 6, or non-finite, stop and diagnose (a logged event, not a result). No other early stopping, no selection on test.
 - The paused A8b MPCM run (batch 7 micro, ~40 min of progress) is superseded; its folder stays in runs/full/A8b_full_mpcm_s0.

## Amendment A9 (2026-12-21 22:08, before the run): faster implementation, ATS full run restarted
- Stopped A8c_full_atsv2_s0 at step 5800 (31 s/update; ~16 days left; 5-day driver timeout). Its outputs are kept.
- Config is unchanged (configs/dsec_ats_v2_full.yaml = the A8c settings): all events, all anchors, batch 14 x accum 2.
- Code changes (speed): GPU pair kernels v2 (two-tier cell list, packed sources, source-centric backward), one origin
  solve / coefficient look-up in the visibility correction, 32-bit sort keys, anchor smoothing noise drawn on the GPU
  (same distribution, different random stream).
- Check on real windows, step-5110 weights, h=2.86 and h=1: loss differs by <= 3e-5, weight-gradient cosine vs old kernel
  >= 0.99988 (old kernel vs itself: >= 0.99992). Brute-force reference test added (tests/test_pair_kernel2.py).
- Measured 2.43 s/update sustained. Fresh start (no resume). Early-abort rule as in A8c.

## Amendment A9b (2026-12-21 22:29, before the run): exact chunked loss, run restarted
- An independent review found that loss_chunk weighted the chunk means by raw event counts. With tv_weight 0.003 and
  anchor_margin 6 (both in the config) this is not the whole-batch loss (A8c disclosed only the TV part).
- Fix: chunks weighted by anchor count; the TV term evaluated once on the whole batch.
  Real data, 2 windows, h=2.86: loss 11.938370 vs 11.938372 whole-batch; gradient relative error 0.0078
  (two identical whole-batch passes: 0.0084). All 63 tests pass on the GPU.
- Stopped A9 at step 450 (kept as runs/full/ats_v2_fast_stopped_inexact_chunk). Fresh start, same config.

## Amendment A10 (2026-12-22 08:18, before the MPCM full run): baseline corrected against the official code
- Ran the official FocusLoss (tub-rip/MotionPriorCMax) and ours on the same real window. Ours was NOT equivalent:
  7-tap zero-padded blur instead of the official 3-tap reflect-padded one, and a border mask 1 px tighter.
  Focus 0.2094 vs official 0.1812, gradient cosine 0.981. Smoothness term identical.
- Weight init also differed: official kaiming fan_out, ours fan_in (both methods).
- Consequence: EVERY earlier MPCM run of ours (all proxy runs, gates A6 / G7_confirm / G7_tuned) used the inexact
  baseline. Those gates compared ATS with a variant of MPCM, not with MPCM, and cannot support a claim about MPCM
  until re-run. The official-weights score (EPE 1.7299) is unaffected: it does not use our loss.
- Fixed: focus equal to 6 digits, gradient relative error 4e-7 (tests/test_mpcm_official.py). MPCM config uses fan_out.
- The running ATS run (A9b) is not touched; it keeps fan_in, which is now a listed difference.
- MPCM full run (configs/dsec_mpcm_full.yaml, seed 0) is queued to start after A9b ends.

## T1: truth-preference test on real data (2026-12-22 14:20, written BEFORE running)
Question: at fixed events, does each alignment loss rank motions by their true error?
- 24 evenly strided DSEC val windows; events uniformly subsampled to at most 1M, same events for every loss.
- Motions: zero; ground truth scaled by s in {0.8,0.9,0.95,1,1.05,1.1,1.2}; official MPCM network; our A9b best.pt so far;
  halfway official->GT. GT is sparse: pixels without GT use the official network's flow in every GT-based motion.
- Losses (data terms, no TV): official MPCM focus (corrected), mean over t_ref {.1,.3,.5,.7,.9}; CMax variance t_ref=0
  and multi-ref {0,.5,1}; ATS h=1 (100k anchors, common random numbers).
- Primary: fraction of windows where loss(GT) < loss(official network). Secondary: mean per-window Spearman(loss, EPE);
  best scale s.
- The thesis "reference-frame losses misrank motion on real data and ATS does not" is SUPPORTED only if ATS prefers GT in
  >= 75% of windows AND MPCM focus does so in <= 50%. If ATS < 75%, ATS is not shown proper on real data. If both >= 75%,
  the bias of MPCM is not visible on real data. Caveats: GT noise, composite boundaries, linear-motion model.

## T2 / T3: strengths specific to the anchored score, real data (2026-12-22 14:37, written BEFORE running)
(T1 interim, 12/24 windows, was seen before writing this; T1 rules unchanged.) Windows: 24 val windows offset by half a
stride from T1's. Two networks: official MPCM weights and our newest A9b best.pt.
- T2 label-free fusion: per 32x32 tile pick the network with the better LOCAL score. Compared rules: ATS mean log score
  of anchors (tile of the trajectory origin); local |Sobel| of the MPCM IWE (mean over 5 t_ref); local IWE variance.
  Same events, no labels. SUPPORTED if the ATS-fused EPE is below BOTH networks in >= 75% of windows AND its mean EPE is
  below both other rules'. Oracle choice reported as the ceiling.
- T3 mini-batching (first 6 windows, at the official flow): keep 10% of items, 4 draws. ATS: 10% of anchors, all events as
  sources. MPCM: 10% of events. Report loss ratio to full and gradient cosine to full. SUPPORTED if |ratio-1| < 1% for ATS
  and its cosine exceeds MPCM's. Disclosure: ATS still reads all events as sources, so this is not equal compute.
- T2/T3 first start was stopped after ~1 min for lack of RAM, before any window finished; no results seen. Rerun unchanged after T1.

## T1 result and T1b (2026-12-22 14:52; T1b written BEFORE running)
T1 (24 windows): GT preferred over the official network: ATS 21/24, MPCM focus 11/24. The pre-set rule passes, BUT the
design is confounded and T1 must NOT be cited alone: the official network was trained on the MPCM loss. Mirror image:
GT preferred over OUR network: ATS 8/24, MPCM 24/24. Spearman(loss, EPE): ATS 0.57, MPCM 0.68, i.e. ATS is not better.
GT motions also borrowed the official flow where GT is missing, which handicaps GT against our network.
- T1b, symmetric: for each network N in {official, ours}, compare N with N+GT (GT where valid, N elsewhere), so the two
  motions differ only at labelled pixels. Same 24 windows, events, losses and seeds as T1.
- "Own-network" rate = loss prefers N+GT when N was trained on that loss; "cross" rate = the other network.
- Claim "ATS follows the truth better than MPCM" SUPPORTED only if ATS own-network rate >= 75% AND exceeds MPCM's
  own-network rate by >= 20 points. Otherwise the claim is dropped.

## V1: source-side exposure (2026-12-22 14:56, written BEFORE running)
Reason: Theorem F1 (paper_theory.md) needs the exposure of each SOURCE inside the sum; the code divides by the exposure of
the smoothed ANCHOR. In a 1-D toy the coded form picks speed 0 at h=4 (training starts at h=4); effect on DSEC unknown.
- Proxy protocol of A6a (4 sequences, 4500 steps, 200k loss events, 24 val windows), seeds 0-4, same new code for both:
  control = visibility anchor-side, anchor_margin 6 (current); source = visibility "source", anchor_margin 0 (theorem form).
- ADOPT source only if mean EPE is lower by >= 0.20 px and no seed is >= 8. Otherwise keep the current form and say so.
- Runs after A9b, before the MPCM full run, which is delayed by it, not changed.

## T2 / T3 results (2026-12-22 15:03): both NOT SUPPORTED under the pre-set rules
- T2 (24 windows): mean EPE official 1.751, ours 2.183; fused by ATS 1.700, MPCM focus 1.683, variance 1.696; oracle 1.375.
  ATS fusion beats both networks in 62% of windows (needed 75%); focus 92%, variance 75%. Claim dropped.
- T3 (6 windows, 10%): loss ratio ATS 0.9999, MPCM 8.37 (mostly a mass scale: 0.84 after dividing by 10);
  gradient cosine ATS 0.705, MPCM 0.799. Fails the cosine condition. Only "anchor subsampling is unbiased" (Thm D1) remains.

## T1b result (2026-12-22 15:12): NOT SUPPORTED. Memory guard stopped it at 14/24 windows; the 75% bar is already unreachable.
- Prefers N+GT over N. Own network: ATS 0/14, MPCM focus 4/14. Cross: ATS 11/14 (official), MPCM 12/14 (ours).
- Claim "ATS follows the truth better than MPCM on real data" is dropped.
- D1 (exploratory diagnosis, no claim): ATS variants on our network vs +GT, with a seam control (official flow pasted at the
  same pixels), 24 windows, 400k events.

## D1 result and V1 amendment (2026-12-22 15:29; V1 has NOT started, no V1 number seen)
- D1, our network, windows where +GT scores better (h=1 / h=3): anchor+margin6 (current) 6 / 5; anchor+m0 23 / 23; source+m0
  23 / 23; source+m6 17 / 23; none+m0 23 / 22; none+m6 0 / 0 of 24. The margin is the main cause, as Theorem F3(b) predicts.
  Caveat: the network was trained WITH margin 6, so the m0 variants are not its "own" loss; only training can settle it.
- V1 becomes a 2x2: visibility {anchor, source} x anchor_margin {6, 0}, seeds 0-4, otherwise unchanged. Control anchor+m6.
  An arm is adopted if its mean EPE is >= 0.20 px below control and no seed >= 8; if several pass, the lowest mean.
- A9b paused at step ~28,150 of 51,100 (last checkpoint 27,594) to free the GPU: its loss has a demonstrated loophole.
  Paused after seeing its val curve (best 2.18, last 2.42); it is reported as paused, never as a finished run.

## T2c: fusion with the CORRECTED local score of Theorem F3(c) (2026-12-22 15:38, written BEFORE running)
T2 used the naive patch score, which F3(b) shows is invalid. Corrected: sum of anchor log scores in the raw-coordinate patch
divided by M, minus the predicted event mass in the patch; source-side exposure, no margin, h=1.
24 NEW windows (offset 0.25 stride; T1 used 0, T2 used 0.5), same two networks and rivals. SUPPORTED if fused EPE beats both
networks in >= 75% of windows AND its mean EPE is below MPCM-focus and variance fusion. One try; no tile-size tuning.

## T2c result: SUPPORTED (24/24 windows beat both networks; mean 0.146 px below focus fusion, 0.152 below variance).
Concern found afterwards: total predicted mass was up to 3.07 instead of 1. Cause: visible_fraction uses [0,W-1], the mass
term [-0.5,W-0.5), so a few edge sources get weights up to 1000.
## S1 stress test (2026-12-22 15:47, written BEFORE running): try to break T2c
24 NEW windows (offset 0.75). Bounds made consistent (mass must be within 1 +- 0.01). Primary: as T2c, tile 32, official+ours.
Controls that must LOSE to the corrected score for the explanation to stand: average of the two flows; smaller-|flow| rule;
mass term alone; log term alone. Also tiles 16 and 64, and a second pair (official + our older A8c network).
Claim kept only if the primary beats both networks in >= 75% of windows and has a lower mean EPE than EVERY control and rival.

## S1 result: claim NOT kept as stated
- Edge bug fixed (mass 0.999-1.001). Corrected score 1.670 vs official 1.857, focus 1.784, variance 1.796, averaging 1.823; beats
  both networks in 96%. BUT log term alone is as good (1.651), so the mass term is NOT what helps; tile64 1.627.
- With the weak older network (EPE 4.84) fusion is WORSE than the official network alone (2.316 vs 1.857): not safe in general.
- Remaining explanation to test: both hypotheses are scored on the SAME raw events per patch (naive binned by trajectory origin).
## S2 (2026-12-22 16:01, written BEFORE running): fresh sequences, three pairs
Sequences with flow GT outside the 24 training and 2 val sequences (zurich_city_01/09/10 where available), 30 windows evenly strided.
Pairs: official+ours, official+older, ours+older. Primary score now: log term alone, tile 32 (chosen from S1, so S1 is not evidence
for it). Rivals per pair: focus, variance, averaging; ablation: same score binned by trajectory origin.
SUPPORTED if, for official+ours, it beats both networks in >= 75% of windows and has the lowest mean EPE of all rules.
SAFE only if for every pair its mean EPE is <= the better single network.

## S2 result (2026-12-22 16:17): NOT SUPPORTED as set (beats both networks in 37%, needed 75%) and NOT SAFE (4.96 vs best single 2.60).
It does beat every rival rule on average for official+ours (focus 10.47, variance 12.13, average 11.66), and same-event binning beats
origin binning (4.96 vs 7.97). Unexpected: official weights EPE 21.6 on these sequences, ours 2.60 (01_a: 1.48 vs 2.13).
## G1 generalisation check (exploratory; written BEFORE running)
300 evenly strided windows of the same 4 sequences. Official weights with (a) our voxel grid, (b) the OFFICIAL VoxelGrid code and
event handling; our A9b best.pt; zero flow. Mean EPE, median-pixel EPE, 3PE, per sequence. If (b) is far better than (a), the gap is our bug.
Not a loss comparison yet: training length, init and code differ; that needs our own MPCM run.

## G1 result (2026-12-22 16:38)
300 windows, 4 unseen sequences: official weights EPE 21.18 (our voxels) / 21.20 (their code), ours 2.38, zero flow 10.26; 3PE 24.9% vs
14.2%; median-pixel 1.29 vs 0.96; ours better in 242/300. Official better on 01_a (1.32 vs 2.17). Not a preprocessing bug.
## G2 matched-protocol check (written BEFORE running): is the LOSS the cause?
Existing proxy networks, identical short protocol (4500 steps, 4 sequences, Adam, same init), 5 seeds each: A6a_scratch_detach_4500 (ATS) vs
SC4500_mpcm (MPCM with the OLD inexact blur; lr 1e-4 vs 5e-5). 60 windows of zurich_city_09_a and 10_b (outside their training set).
Loss is a plausible cause if every ATS seed beats every MPCM seed in mean EPE. Preliminary only: must be repeated with the corrected loss.
Also: official-vs-ours error split into pixels near events (3x3) / far from events, and rows.
## P1 (queued after V1): corrected MPCM loss, same proxy protocol, seeds 0-4, lr 1e-4, official init, no clipping; scored on val and as in G2.

## G2 result (2026-12-22 16:55): every ATS seed beats every MPCM seed on unseen 09_a/10_b
EPE ATS 2.28 2.61 2.60 2.71 2.36; MPCM (old blur) 12.59 10.03 19.26 17.02 17.62. Official weights 24.49, our full run 2.29.
99% of labelled pixels there have an event within 1 px. Confounds left: old blur, lr 1e-4 vs 5e-5, bandwidth anneal, init.
## V1 futility change: source-side arms dropped after seed 0 (6.36, 6.35 vs control 3.84). Theorem F1's form does NOT help in training.
anchor_m0 vs anchor_m6 continues to 5 seeds with the original 0.20 px rule.
## P1 (moved ahead) and P1b, written BEFORE running. Corrected MPCM loss, proxy protocol, seeds 0-4.
P1: official settings (lr 1e-4, fan_out, no clip). P1b: ATS settings (lr 5e-5, fan_in, clip 10); only the loss and the ATS bandwidth
schedule then differ. Scored on G2's 60 windows and the 24 val windows against ATS (A6a seeds 0-4).
Claim "the ATS loss generalises to unseen noisy scenes where MPCM fails" SUPPORTED if in BOTH arms every MPCM seed is worse than every
ATS seed on G2 windows AND the ratio of mean EPEs is >= 2.

## M1 mechanism test on failing scenes (2026-12-22 16:58, written BEFORE running)
T1b's symmetric test (network N vs N with GT pasted at labelled pixels) on 20 windows of zurich_city_09_a/10_b, tile and settings unchanged.
"MPCM's loss itself rewards the failure" SUPPORTED if MPCM focus prefers the official network over official+GT in >= 75% of windows.
If instead it prefers GT, the failure is generalisation/optimisation, not the loss optimum. ATS reported alongside.

## M1 result (2026-12-22 17:07): SUPPORTED. MPCM focus prefers the official network (EPE 27.4) to official+GT (10.9) in 16/20 windows,
and to our network (EPE 2.35) in 20/20. ATS prefers official+GT to official in 20/20 and our network to the official one in 17/20.
Limit: ATS still prefers our network to ours+GT in 19/20 (difference 0.001; EPE 2.35 vs 1.29). Not exactly right either.

## N1 is noise herding the real cause? (2026-12-22 17:24, written BEFORE running; from paper_theory_noise.md)
12 failing windows (09_a/10_b, official EPE > 10); wrong flow = official, reference = GT pasted over our network.
 a) RMS divergence and RMS curl of the flow (px/window per px) for official / ours / GT-ish. Herding REFUTED if the official flow's RMS divergence
    is not larger than 2x the reference's in >= 9/12.
 b) Thinning events to 50/25/10%: herding predicts the relative focus gain of the wrong flow shrinks monotonically on average.
 c) Shuffling event times within the window (destroys motion, keeps the image): herding predicts the gain persists (> half).
 d) 8 clean val windows, wrong flow borrowed from a failing window vs the official flow there; uniform Poisson noise 0/1/2/4 per pixel per
    polarity. Herding predicts MPCM's preference moves towards the wrong flow with noise and flips in >= 4/8 at 4; ATS never flips.
Mechanism SUPPORTED if a, b, c and d all hold; otherwise report which failed.

## N1 result (2026-12-22 17:31): a, b, c hold; d FAILED -> mechanism NOT established
a) official flow RMS divergence 14.1 vs reference 1.14, > 2x in 12/12. b) mean gain 7.7/5.1/3.2/1.4% at 100/50/25/10% events.
c) shuffled event times keep 84% of the gain (6.4%). d) noise raises MPCM's relative score of the borrowed flow (-58% to -20%) but flips 0/8;
ATS flipped 1/8 (margin 0.0003). Design flaw seen afterwards: a borrowed flow cannot match the window's edges, as the theorem requires.
## N2 noise dose-response of the NETWORKS (written BEFORE running)
24 val windows, uniform Poisson noise 0/0.5/1/2/4 per pixel per polarity added to the events; networks: official, ours, 5 ATS + 5 old-MPCM proxies.
Also MPCM focus of the official network's flow on noisy input vs its own clean-input flow, on the noisy events (6 windows).
Noise as cause SUPPORTED if at noise 2 official EPE >= 3x its clean EPE while ours <= 1.5x, AND every MPCM proxy degrades by a larger factor than
every ATS proxy. Loss rewards it if focus prefers the noisy-input flow in >= 5/6. Synthetic noise on real windows; not real night noise.

## N2 result (2026-12-22 18:01): uniform noise REFUTED as the cause
EPE factor at noise 2: official 2.72, ours 2.77; ATS proxies 1.51-1.88, MPCM proxies 1.13-1.60 (MPCM more robust). Focus prefers the noisy-input
flow 0/6, 0/6, 0/6, 2/6. The herding theorem stands as mathematics but does not explain the unseen-sequence failures.
## C1 cause search (EXPLORATORY): 24 windows of 09_a/10_a/10_b; which tiles fail (event count, polarity balance, repeat rate, GT speed), and does
the official network recover when the busiest pixels are removed, events are thinned, or voxel values are clipped?

## P1 s0 early look and C1 (2026-12-22 18:08)
P1 s0 (corrected MPCM, official settings): val 4.74, unseen EPE 74.7 (old-blur s0 12.6, ATS s0 2.28). One seed; P1 rule unchanged.
C1 (exploratory): 19.6% of tiles have official EPE > 10. Fail rate by polarity balance quintile 57/21/11/7/2% (balanced first), by event density
4/7/13/22/53%. Removing busiest 5% pixels, thinning or clipping does not cure it (26.8 -> 17-27); ours 2.6-3.6 throughout.
## FL1 flicker test (written BEFORE running): 100 Hz mains flicker
Per 16x16 tile: signed event count in 1 ms bins; index = share of non-DC spectral power at 100 Hz (+-10 Hz); controls 70 and 130 Hz. 40 windows of
09_a/10_a/10_b (other windows than C1), plus 40 val windows for prevalence.
Flicker SUPPORTED if AUC(index -> official EPE > 10) >= 0.75, exceeds both control bands by >= 0.10, AND within the densest quintile the fail
rate of the top index tercile is >= 2x the bottom one.

## FL1 result (2026-12-22 18:11): SUPPORTED (all pre-set conditions met)
100 Hz index AUC 0.81 (70 Hz 0.15, 130 Hz 0.16); densest quintile fail rate 29% (low index) vs 67% (high). Tiles with > 50% power at 100 Hz: 62.6% of
unseen-sequence tiles, 0.0% of val tiles. On them EPE official 33.27, ours 2.20; elsewhere 3.72 vs 2.00. Association, not yet intervention.

## J1 causal intervention on the 100 Hz rhythm (2026-12-22 18:34, written BEFORE running; from paper_theory_flicker.md)
30 windows of 09_a/10_a/10_b. Event times jittered with equal variance (8.33 ms^2): ERASE = uniform +-5 ms (removes 100 Hz); KEEP = +-10 ms whole-period
jump with prob 1/12 (keeps it). Networks: official, ours, P1_s0, ats_s0. Loss preference (12 windows): focus(official's original flow) vs GT-pasted.
RHYTHM is causal for the network if official EPE under ERASE <= 0.5x as-is AND KEEP >= 0.8x as-is. If neither changes: rhythm not causal; dense
area-filling events are the remaining candidate. The theory predicts the loss preference is unchanged by both.

## B1 benchmark push (2026-12-22 18:49, written BEFORE running)
Target to beat on the DSEC test server: 1.78 (Guo et al., arXiv 2503.17262; UNVERIFIED reading), then 2.33 (Paredes-Valles), 3.20 (MPCM).
B1 = continue from A9b best.pt (epoch 52, val 2.18): 20 epochs (~10,220 steps), cosine lr 5e-5 -> 0, fresh optimiser, h fixed at 1,
anchor_margin 0 (loophole found in D1), everything else as A9b. Two changes at once: this is a performance run, not an ablation.
Report the LAST checkpoint (no selection on val) and best.pt separately; also the 300 unseen windows of G1 (never used for selection).
Success: last-checkpoint val EPE < 1.73 (official weights). P1/P1b/V1 resume afterwards, rules unchanged.

## J1 result (2026-12-22 18:54): RHYTHM IS CAUSAL for the network (both conditions met); loss preference unchanged, as the theory predicted
30 windows, EPE as-is / ERASE 100 Hz / KEEP 100 Hz (equal jitter): official 19.15 / 7.89 / 18.62; P1_s0 (corrected MPCM) 67.74 / 12.84 / 66.56;
ours 2.23 / 2.31 / 2.29; ats_s0 2.21 / 2.33 / 2.30. Ratio 0.41 (needed <= 0.5) and 0.97 (needed >= 0.8).
Focus gain of the wrong flow +0.0037 / +0.0037 / +0.0042; prefers wrong 9/12, 8/12, 9/12.
Not fully explained: official still 7.89 without the rhythm (ours 2.3). Remaining part: dense area-filling events, where the loss is nearly blind.

## Literature read in full (2026-12-22 20:41)
Guo et al. 2503.17262: test EPE 1.78 / AE 6.44 / %Out 11.24 confirmed in Table 3 (12_a: 1.92). Same 24 training sequences, U-Net, 130 epochs, lr 1e-3 -> 1e-4,
batch 24; loss 30 PhE + CMax + 10 flow TV + .001 intensity TV + temporal consistency; 16 px output pooling. Their flow-only CMax ablation: 3.13; w/o TC 2.01.
MPCM 2407.10802: 3.20 confirmed; 12_a 8.33; paper says 50 epochs (public config 100). Paredes-Valles: night sequences 00/01/09/10 REMOVED from training;
flicker called "inherent to contrast maximization". Output pooling (16 px, value from Guo) tested on 100 val windows as a no-label post-process.

## PLAN APPROVED (2026-12-22 20:55): ~/.claude/plans/purrfect-greeting-dream-of-...md. Gates G0, G1, G2 as defined there, written BEFORE running.
G0: Guo et al. public weights on G1's 300 windows (09_a, 10_a, 10_b, 01_a) + 100 val windows, their own preprocessing.
EPE > 5 at night: "even the best method fails"; <= 3: claims narrowed to sharpness-only losses and adaptation.

## G1 / G2 details (2026-12-22 20:56, written BEFORE running; queued after B1, before the remaining P1/P1b/V1 runs)
G1 start: official MPCM weights. Unlabelled night data: zurich_city_09_b, 09_c, 09_d, 09_e (no flow labels exist for them). 1000 steps, batch 14, Adam
lr 1e-5 constant, clip 10, all events, seeds 0-2. Arms: bn (lr 0: only BatchNorm statistics refresh; control ADDED to the approved plan),
mpcm (its own full loss), ats (h 1, margin 0, TV .003), marked (same + polarity). The Guo-style loss is DEFERRED: the MPCM network has no intensity head,
so it will be tested from Guo's own network instead (deviation from the plan).
Scored at the LAST step: 300 windows of 09_a/10_a/10_b, 100 val windows. Same city and camera as the adaptation data; 09_a may be the same drive.
GO if ats or marked: mean night EPE <= 0.5x the unadapted network AND <= 0.8x the bn arm, val EPE <= 1.10x unadapted; and mpcm does not meet this.
G2: marked vs unmarked, proxy protocol of V1 (anchor visibility, margin 0), seeds 0-4. Adopt marked if val EPE >= 0.20 lower and night EPE not worse.
- G0 first start (normalised input, wrong for Guo: their loader default is norm_type=None) stopped with no results read; rerun with raw voxels.

## G0 result (2026-12-22 21:15): Guo et al. DOES hold up at night (1.72 <= 3) -> claims NARROWED as pre-set
300 night windows / 100 val: Guo 1.72 / 1.70; ours (B1 at epoch 4, unfinished) 2.00 / 1.93; MPCM 21.18 / 1.72. Flicker tiles: Guo 1.90, ours 2.00, MPCM 32.28.
"Self-supervised methods fail at night" is FALSE. Only sharpness-only training fails among the networks tested. Guo is better than ours on both sets.
Channel order verified (swapped 15.64). On day val Guo and MPCM are equal (1.70 vs 1.72).
Working hypothesis (NOT tested): the photometric term is also anchored to raw measurements (each event's own polarity), which is what protects Guo.
Confounds: strong flow TV, 16 px pooling, bilinear decoder, 130 epochs at lr 1e-3.

## B1 and G1 results (2026-12-23 05:59)
B1 LAST: val EPE 1.847 (1212 windows), unseen 1.956 (300). Target < 1.73 NOT met. Constant 2.18 -> 1.85 in 20 epochs.
G1 (3 seeds, last step; night / day EPE): start 23.06 / 1.75. mpcm 48.06 55.86 49.35 / 2.11 2.99 2.23. bn 34.44 35.79 34.42 / 2.14 2.23 2.14.
ats 2.07 2.10 2.02 / 2.92 2.87 2.92. marked 1.99 2.06 1.97 / 2.03 2.02 2.06.
Night conditions met by ats and marked (0.09x start, 0.06x bn). Day condition (<= 1.92) NOT met: marked 2.03 (1.16x), ats 2.90 (1.66x). So the pre-set
GO rule is formally NOT met. BatchNorm refresh alone costs 1.24x on day; marked is better than that control on both sets.

## K1 the anchoring principle (2026-12-23 06:00, written BEFORE running; G0, G1 and two G2 seeds already seen)
Same network, init (fan_out), data, 4500 steps, Adam lr 1e-4, clip 10, batch 7; ONLY the loss differs. Seeds 0-2.
S = MPCM focus loss; S+TV = S + 10*mean|grad flow| (smoothing control); S+B = S + TV + 30*photometric error (Guo's terms and weights, without temporal
consistency or pooling); A = marked anchored score (margin 0, h 4->1); A+B = A + TV + 30*photometric. Weights are Guo's; none is tuned for ours.
Night = 300 windows of 09_a and 10_b only (10_a is in the unlabelled training data). Day = 100 val windows.
P1 "anchoring makes a loss safe": every seed of S and S+TV has night EPE >= 2x the worst seed of S+B, A and A+B.
P2 "smoothing is not what protects": S+TV night EPE >= 2x S+B (means).
P3 "anchor both": A+B has lower mean day AND night EPE than S+B, and than A.
Each is judged separately. If S+TV is safe, the principle is refuted as the explanation of Guo's robustness.

## G2 result (2026-12-23 18:48): marked score ADOPTED
5 seeds, marked vs unmarked: day 3.23 vs 3.84 (-0.61, needed -0.20), night 1.96 vs 2.58; better in 5/5 seeds on both.
K1 did not start on 23 Dec 07:33: tests/test_extra_losses.py left its events on the CPU (test bug, loss code unchanged). GPU idle ~11 h. Fixed, K1 rules unchanged.
## F1 full run (written BEFORE K1 results): starts automatically after K1
100 epochs from scratch, batch 14 x accum 2, 24 official sequences, AdamW wd .01, lr 1e-4 cosine to 0, clip 10, h 4->1 over 30%, margin 0, marked, seed 0.
Loss = A+B (flow TV 10, photometric 30) if K1 A+B has lower mean day AND night EPE than A; otherwise A. LAST checkpoint is the result; evaluated on 1212 val and
300 unseen windows (01_a, 09_a, 10_a, 10_b; none in the 24 sequences).

## K1 partly INVALID (2026-12-23 22:08)
Seed 0: STV, SB, AB all day EPE 11.7-12.2, AE 82-89 deg (= near zero flow). Cause: flow_tv=10 applied to our unpooled full-resolution flow; Guo apply
their weight after 16 px pooling. Our "Guo-style" loss was therefore NOT a faithful baseline; P1, P2, P3 cannot be judged. Arms STV/SB/AB stopped.
S and A continue (seeds 0-2). F1 uses loss A (the pre-set rule also selects A on seed 0). Any Guo-style rerun needs pooling + a new pre-registration.

## K2 corrected K1 arms (2026-12-23 22:20, written BEFORE running; K1 S/A results seen)
flow_pool=16 (Guo's pool + bilinear upsample; half-pixel offset from theirs) before TV/photometric and at evaluation. Arms, seeds 0-2, K1 settings:
STV = focus+pool+TV10; SB = STV + 30*photometric; AP = marked anchored+pool+TV10; AB = AP + 30*photometric. Still no temporal consistency,
no bilinear decoder, lr 1e-4 not 1e-3: "Guo-style", not Guo.
Gate: STV seed 0 day EPE >= 8 (near zero flow) -> stop K2.
Judged with K1's S and A: P1' S and STV night >= 2x the worst of SB, AP, AB per seed; P2' STV night >= 2x SB (means); P3' AB lower mean day AND night
than SB, and than AP. F1 keeps its rule: A+B only if AB has lower mean day AND night than K1's A.

## K2 amendment (2026-12-23 22:34, BEFORE any K2 run)
CPU check (scripts/experiments/check_guo_loss.py, 16 val windows, 200k events), Guo's own flow vs zero flow: focus 0.95 vs 1.49; 10*TV 1.45 vs 0;
30*PhE 2.67 vs 5.04. So focus+10*TV PREFERS ZERO FLOW (2.40 vs 1.49): weight 10 is not Guo's scaling in our implementation (their training code is
not public). Flow TV weight changed to 1.0 (chosen so TV of a good flow is well under the focus gain; NOT tuned on any result). Gate now per arm:
an arm whose seed 0 has day EPE >= 8 skips its other seeds. AP also uses weight 1. Everything else in K2 unchanged.

## K1 / K2 results (recorded 2026-12-24; rules above not edited). Mean EPE, seeds 0-2; day = 100 val windows, night = 300 windows of 09_a, 10_b
S (focus) 6.72 / 53.32. A (marked anchored) 3.01 / 1.74. STV (focus+pool+TV1) 5.97 / 3.46. AP (marked+pool+TV1) 6.82 / 4.16.
SB (seed 0 only) 10.12 / 7.33, AB (seed 0 only) 11.72 / 8.70: both collapsed under the per-arm gate (photometric arms are not a working baseline).
P1' NOT met (STV night is not >= 2x the worst of SB, AP, AB). P2' NOT met. P3' NOT met. With SB and AB collapsed, P2' and P3' say nothing
about the photometric term. Observed, not pre-registered: pooling + TV alone takes the focus loss from 53.3 to 3.5 px at night, so
"sharpness training fails at night" holds only WITHOUT flow smoothing in this proxy. Pooling hurts the marked arm (A 1.74 -> AP 4.16).
F1 (loss A, seed 0) stopped by the user on 24 Dec at step ~6600 of ~51100 (val EPE 3.31 at epoch 11); resumable from last.pt.
