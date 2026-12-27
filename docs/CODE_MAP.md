# Code map: what every file does

Start with these four: `atl/objectives/ats.py` (our score), `atl/train/trainer.py` (the training loop),
`atl/motion/trajectories.py` (how network output becomes motion), `csrc/atl_cuda_pairs.cu` (the fast kernel).

Path of one training step: `scripts/run.sh` -> `scripts/train.py` -> `Trainer` -> `voxel_grid` -> `UNet` ->
`PixelTrajectories` -> loss -> `csrc` kernels -> gradient. Conventions: [ARCHITECTURE.md](ARCHITECTURE.md).

## Ordered experiments
| file | what it does |
|---|---|
| [run/README.md](../run/README.md) | The order of steps, datasets, expected output. Start here to run experiments. |
| [run/config.sh](../run/config.sh) | Data and output paths, GPUs, seeds, batch size. |
| `run/00_*.sh` ... `run/10_*.sh` | One script per step; each writes a log to `run/logs/`. |
| [run/common.sh](../run/common.sh) | Shared setup: environment, logging, one seed per GPU. |
| `run/reference_logs/` | Output of each step on an RTX 5090. |
| [environment-v100.yml](../environment-v100.yml) | Environment for V100 (CUDA 12.6). |

## Entry scripts

| File | What it does |
|---|---|
| [scripts/adapt.sh](../scripts/adapt.sh) | Adapt a trained network to new recordings without labels. |
| [scripts/collect_results.py](../scripts/collect_results.py) | Markdown table (mean and spread over seeds) from the csv files written by scripts/evaluate.py --csv. |
| [scripts/env.sh](../scripts/env.sh) | Compiler settings for the CUDA kernels. |
| [scripts/evaluate.py](../scripts/evaluate.py) | EPE / AE / NPE of a checkpoint on the DSEC validation windows (also split into event and event-free pixels). |
| [scripts/run.sh](../scripts/run.sh) | Train one method on 1, 2 or 4 GPUs; resumes. |
| [scripts/seeds.sh](../scripts/seeds.sh) | Several seeds: train, evaluate day and night, print a table. |
| [scripts/train.py](../scripts/train.py) | Train dense continuous-time motion with a pluggable loss. |

## Data scripts

| File | What it does |
|---|---|
| [scripts/data/check_dataset.py](../scripts/data/check_dataset.py) | Check a DSEC train folder before spending GPU time: every file present and readable. |
| [scripts/data/download_dsec.sh](../scripts/data/download_dsec.sh) | Download exactly the DSEC files used. |
| [scripts/data/official_train_seqs.txt](../scripts/data/official_train_seqs.txt) | The 24 training recordings. |
| scripts/data/test_timestamps/ | The official time windows of the 7 test recordings. |

## Tools

| File | What it does |
|---|---|
| [scripts/tools/convert_mpcm_checkpoint.py](../scripts/tools/convert_mpcm_checkpoint.py) | Load an official MotionPriorCMax DSEC U-Net checkpoint (Lightning .ckpt or extracted weights) into atl's UNet. |
| [scripts/tools/dsec_submit.py](../scripts/tools/dsec_submit.py) | DSEC-Flow test-set inference -> benchmark submission folder (zip and upload to the DSEC website). |

## Configs

| File | What it does |
|---|---|
| [configs/dsec_ats.yaml](../configs/dsec_ats.yaml) | Short comparison config, ours. |
| [configs/dsec_ats_v2_full.yaml](../configs/dsec_ats_v2_full.yaml) | Full run, unmarked version; base for proxy runs. |
| [configs/dsec_mpcm.yaml](../configs/dsec_mpcm.yaml) | Short comparison config, baseline. |
| [configs/dsec_mpcm_full.yaml](../configs/dsec_mpcm_full.yaml) | Full run of the MPCM baseline. |
| [configs/dsec_ours_full.yaml](../configs/dsec_ours_full.yaml) | Full run of our method (marked score). |
| [configs/smoke_synth.yaml](../configs/smoke_synth.yaml) | CPU smoke test on synthetic data. |

## Losses (the research)

| File | What it does |
|---|---|
| [atl/objectives/__init__.py](../atl/objectives/__init__.py) | Alignment objectives: reference-frame baselines (CMax family, MotionPriorCMax) and anchored scores (ours). |
| [atl/objectives/ats.py](../atl/objectives/ats.py) | Anchored Transport Score (ours) and unsupervised evaluation metrics. |
| [atl/objectives/base.py](../atl/objectives/base.py) | Objective interface + shared image-of-warped-events (IWE) machinery. |
| [atl/objectives/cmax.py](../atl/objectives/cmax.py) | Reference-frame baselines: contrast maximisation and its descendants. |
| [atl/objectives/mpcm.py](../atl/objectives/mpcm.py) | Faithful re-implementation of the MotionPriorCMax loss (Hamann et al., ECCV'24; official code github.com/tub-rip/MotionPriorCMax, src/losses/focus.py, MIT licence), ported to packed events / (x, y) or |
| [atl/objectives/photometric.py](../atl/objectives/photometric.py) | Event-based photometric error (Guo et al., ICCV 2025, arXiv 2503.17262, eqs. |

## Training

| File | What it does |
|---|---|
| [atl/train/__init__.py](../atl/train/__init__.py) | Self-supervised training with a pluggable loss. |
| [atl/train/trainer.py](../atl/train/trainer.py) | Self-supervised training of dense continuous-time motion with a pluggable alignment loss. |

## Data loading

| File | What it does |
|---|---|
| [atl/data/__init__.py](../atl/data/__init__.py) | Data: dataset registry, DSEC loaders and the synthetic event-camera simulator. |
| [atl/data/dsec.py](../atl/data/dsec.py) | DSEC loaders: event slicing, rectification, flow ground truth, benchmark PNG format. |
| [atl/data/ram_cache.py](../atl/data/ram_cache.py) | RAM-resident event-window cache and a threaded prefetching batch loader (speed only, data is identical). |
| [atl/data/registry.py](../atl/data/registry.py) | Dataset registry: the trainer asks for a dataset by name, so adding one does not touch the trainer. |
| [atl/data/synthetic.py](../atl/data/synthetic.py) | Synthetic DVS simulator with an *exact* ground-truth motion. |
| [atl/data/synthetic_dataset.py](../atl/data/synthetic_dataset.py) | Random synthetic samples in DSEC item format (CPU smoke tests and trainer unit tests). |

## Motion models

| File | What it does |
|---|---|
| [atl/motion/__init__.py](../atl/motion/__init__.py) | Motion models: how an event at (x, t) is transported to another time. |
| [atl/motion/base.py](../atl/motion/base.py) | Motion model interface. |
| [atl/motion/parametric.py](../atl/motion/parametric.py) | Parametric and dense *autonomous* velocity fields v(x; theta) (time-invariant within a window). |
| [atl/motion/trajectories.py](../atl/motion/trajectories.py) | Dense continuous-time pixel trajectories (MotionPriorCMax, Hamann et al. |

## Networks

| File | What it does |
|---|---|
| [atl/models/__init__.py](../atl/models/__init__.py) | Networks: the MotionPriorCMax-matched U-Net and the EVIMO2 RAFT-spline adapter. |
| [atl/models/bflow_adapter.py](../atl/models/bflow_adapter.py) | Adapter for MotionPriorCMax's EVIMO2 backbone (RAFT-spline / BFlow, src/models/raft_spline in the official repo). |
| [atl/models/e2fai.py](../atl/models/e2fai.py) | Guo et al.'s network, to run their public weights. Takes un-normalised voxels. |
| [atl/models/unet.py](../atl/models/unet.py) | Networks. |

## Low-level operations

| File | What it does |
|---|---|
| [atl/ops/__init__.py](../atl/ops/__init__.py) | Low-level differentiable ops with C++/CUDA fast paths and pure-torch references. |
| [atl/ops/_ext.py](../atl/ops/_ext.py) | JIT build + load of the C++/CUDA extension (csrc/). |
| [atl/ops/functional.py](../atl/ops/functional.py) | Differentiable ops with C++/CUDA fast paths. |
| [atl/ops/reference.py](../atl/ops/reference.py) | Pure-torch reference implementations (differentiable through autograd). |

## GPU and CPU kernels

| File | What it does |
|---|---|
| [csrc/atl_cpu.cpp](../csrc/atl_cpu.cpp) | CPU (OpenMP) versions of the low-level operations, and the Python bindings. |
| [csrc/atl_cuda.cu](../csrc/atl_cuda.cu) | First-generation CUDA kernels: splat, gather, voxel grid, pair sums. |
| [csrc/atl_cuda_pairs.cu](../csrc/atl_cuda_pairs.cu) | Fast pair kernels used in training: the core of the speed-up. |
| [csrc/atl_ops.h](../csrc/atl_ops.h) | Shared declarations for CPU and CUDA code. |

## Core, metrics, estimators

| File | What it does |
|---|---|
| [atl/__init__.py](../atl/__init__.py) | Package marker and version. |
| [atl/core/__init__.py](../atl/core/__init__.py) | Core data structures (packed event batches). |
| [atl/core/events.py](../atl/core/events.py) | Packed event container used by every module. |
| [atl/estimators/__init__.py](../atl/estimators/__init__.py) | Model-based (per-window, no learning) estimation utilities. |
| [atl/estimators/fit.py](../atl/estimators/fit.py) | Model-based estimation: optimise motion parameters of one (batch of) window(s) under any objective. |
| [atl/eval/__init__.py](../atl/eval/__init__.py) | Evaluation metrics (DSEC / EVIMO2 protocols). |
| [atl/eval/flow_metrics.py](../atl/eval/flow_metrics.py) | Optical-flow metrics as used by the DSEC benchmark / MotionPriorCMax. |
| [atl/suite/__init__.py](../atl/suite/__init__.py) | Failure-mode suite (F1-F4): every objective through the same synthetic tasks. |
| [atl/suite/tasks.py](../atl/suite/tasks.py) | Failure-mode suite: every objective, same data, same motion classes, same optimiser. |

## Tests

| File | What it does |
|---|---|
| [tests/conftest.py](../tests/conftest.py) | Pytest setup: make the repository importable without installing it. |
| [tests/ddp_worker.py](../tests/ddp_worker.py) | Two-process (gloo, CPU) training through the chunked loss: the ranks must end with identical weights. |
| [tests/mpcm_official.pt](../tests/mpcm_official.pt) | Values and gradients from the official MPCM loss, used by a test. |
| [tests/test_chunked_loss.py](../tests/test_chunked_loss.py) | The chunked loss must give the whole-batch loss and gradient, with the smoothness term and anchor margin on. |
| [tests/test_configs.py](../tests/test_configs.py) | Every shipped config must load, with numbers where numbers are expected, and its loss must build. |
| [tests/test_data.py](../tests/test_data.py) | Tests of the data package: the simulator's mathematical contract and the DSEC loader plumbing. |
| [tests/test_ddp.py](../tests/test_ddp.py) | Multi-process training path (runs on CPU, so it needs no GPU). |
| [tests/test_extra_losses.py](../tests/test_extra_losses.py) | Splitting the backward pass at the network output, and the extra terms, must not change gradients. |
| [tests/test_knn.py](../tests/test_knn.py) | The MPCM neighbour search runs on KeOps on a GPU and equals brute force. |
| [tests/test_loop_options.py](../tests/test_loop_options.py) | Options added for the proxy-experiment loop: defaults must be no-ops, new knobs must act. |
| [tests/test_marked.py](../tests/test_marked.py) | Marked anchored score: equals the brute-force log-likelihood of (position, polarity), and prefers polarity-consistent motion. |
| [tests/test_mpcm_official.py](../tests/test_mpcm_official.py) | Our MotionPriorCMax loss against values and gradients produced by the official FocusLoss (tub-rip/MotionPriorCMax). |
| [tests/test_objectives.py](../tests/test_objectives.py) | Motion models and losses: group and inversion properties, collapse behaviour, properness of the anchored score, file formats. |
| [tests/test_ops.py](../tests/test_ops.py) | C++ (and, where available, CUDA) ops agree with the pure-torch references, values and gradients. |
| [tests/test_pair_kernel2.py](../tests/test_pair_kernel2.py) | v2 CUDA pair kernel against the brute-force reference: value and gradient, including fast outliers and tau < 1. |
| [tests/test_photometric.py](../tests/test_photometric.py) | Photometric error: zero at the truth of a moving ramp, positive elsewhere, and trainable end to end. |
| [tests/test_ram_cache.py](../tests/test_ram_cache.py) | The RAM cache must hand the trainer exactly the data the streaming loader would (speed-only change). |
| [tests/test_source_weights.py](../tests/test_source_weights.py) | Weighted pair sums (source-side exposure) against brute force, on the CPU kernel and, if present, the CUDA kernel. |
| [tests/test_visibility.py](../tests/test_visibility.py) | visible_fraction with a cached trajectory origin equals the naive per-slice transport. |

## Profiling and checks

| File | What it does |
|---|---|
| [tools/check_chunk.py](../tools/check_chunk.py) | Whole-batch vs chunked loss and weight gradient on real windows (anchor smoothing noise off, so both are exact). |
| [tools/check_kernels.py](../tools/check_kernels.py) | Old vs new pair kernel on real windows with a trained checkpoint: loss and weight-space gradient. |
| [tools/pair_stats.py](../tools/pair_stats.py) | Workload statistics of the exact ATS pair kernel on real windows (CPU only; counts, not timings). |
| [tools/profile_step.py](../tools/profile_step.py) | Stage-by-stage GPU timing of real optimizer steps (same code path as training: Trainer._chunked_step). |

## Benchmarks

| File | What it does |
|---|---|
| [bench/bench_ops.py](../bench/bench_ops.py) | Timing of the low-level ops and of every loss on one realistic window. |

## Research test scripts

| File | What it does |
|---|---|
| [scripts/experiments/cause_search.py](../scripts/experiments/cause_search.py) | C1: where and why does the official network fail on unseen sequences? Tile statistics and input interventions. |
| [scripts/experiments/check_guo_loss.py](../scripts/experiments/check_guo_loss.py) | Does our Guo-style loss prefer Guo's own trained flow to zero flow? If not, the loss is mis-scaled (CPU is enough). |
| [scripts/experiments/diag_dense_drift.py](../scripts/experiments/diag_dense_drift.py) | Where does dense-field drift come from? Fit pixel trajectories from GT under an objective, then compare GT vs fitted on HELD-OUT events restricted to the interior (margin m px), where field-of-view en |
| [scripts/experiments/diagnose_own_network.py](../scripts/experiments/diagnose_own_network.py) | D1: why does ATS prefer our own network to the ground truth? Variants of the score, with a seam control. |
| [scripts/experiments/diagnose_own_network_controls.py](../scripts/experiments/diagnose_own_network_controls.py) | D1 controls: as diagnose_own_network.py, with other visibility and margin settings, to see which one causes the preference. |
| [scripts/experiments/exp_dense_trajectories.py](../scripts/experiments/exp_dense_trajectories.py) | F6: dense per-pixel trajectories (MotionPriorCMax's representation) optimised directly under each objective. |
| [scripts/experiments/exp_dsec_modelbased.py](../scripts/experiments/exp_dsec_modelbased.py) | Real data, no learning: per-window dense flow fitted under each objective on DSEC ground-truth windows. |
| [scripts/experiments/flicker.py](../scripts/experiments/flicker.py) | FL1: is 100 Hz mains flicker what breaks the sharpness-trained network? |
| [scripts/experiments/fusion_stress.py](../scripts/experiments/fusion_stress.py) | S1 stress test of the tile-by-tile mixing of two networks (T2c), with an older third network. |
| [scripts/experiments/fusion_unseen.py](../scripts/experiments/fusion_unseen.py) | T2c follow-up (S2): mix two flow networks tile by tile without labels, on fresh night sequences. |
| [scripts/experiments/g0_guo_night.py](../scripts/experiments/g0_guo_night.py) | G0: does the published network of Guo et al. |
| [scripts/experiments/generalisation.py](../scripts/experiments/generalisation.py) | G1: official MotionPriorCMax weights and ours on labelled sequences outside both training sets. |
| [scripts/experiments/jitter.py](../scripts/experiments/jitter.py) | J1: does the 100 Hz rhythm itself break the networks or the focus loss? |
| [scripts/experiments/local_scores.py](../scripts/experiments/local_scores.py) | T2 / T3: mix two flow networks tile by tile using a label-free score, and compare how losses behave on mini-batches. |
| [scripts/experiments/local_scores_corrected.py](../scripts/experiments/local_scores_corrected.py) | T2c: as local_scores.py, with the corrected local score of Theorem F3(c). |
| [scripts/experiments/mechanism_unseen.py](../scripts/experiments/mechanism_unseen.py) | M1: on failing night windows, does each loss prefer the official network's wrong flow to the same flow with ground truth pasted in? |
| [scripts/experiments/noise_dose.py](../scripts/experiments/noise_dose.py) | N2: how do trained networks degrade when uniform noise is added to real windows? |
| [scripts/experiments/noise_herding.py](../scripts/experiments/noise_herding.py) | N1: falsification tests of the noise-herding mechanism on real DSEC windows. |
| [scripts/experiments/output_pooling.py](../scripts/experiments/output_pooling.py) | Does average-pooling the predicted flow (no retraining) change validation error? Use: python output_pooling.py DATA_ROOT name=checkpoint.pt ... |
| [scripts/experiments/run_all_evidence.sh](../scripts/experiments/run_all_evidence.sh) | Runs the early synthetic experiments in order. |
| [scripts/experiments/run_suite.py](../scripts/experiments/run_suite.py) | Run the failure-mode suite and write outputs/suite_<mode>.md (+ .json). |
| [scripts/experiments/scan_collapse.py](../scripts/experiments/scan_collapse.py) | Quick cross-baseline collapse scan: data = pure translation; model = translation + zoom (contains a contraction path). |
| [scripts/experiments/truth_preference.py](../scripts/experiments/truth_preference.py) | T1: do alignment losses prefer the true motion on real DSEC windows? (CPU or GPU; no training.) |
| [scripts/experiments/truth_preference_symmetric.py](../scripts/experiments/truth_preference_symmetric.py) | T1b: on validation windows, does each loss prefer a network's flow or the same flow with ground truth pasted in? |
| [scripts/experiments/unseen_many.py](../scripts/experiments/unseen_many.py) | Score many checkpoints on fixed unseen windows; split errors by distance to events and by image third. |

## Not part of the method

| Folder | Contents |
|---|---|
| `research/` | earlier prototypes, unused by `atl` |
| `results/` | outputs of early synthetic experiments |
| `docs/archive/` | superseded notes |
| `runs/`, `data/` | local training outputs and DSEC; not in git |
