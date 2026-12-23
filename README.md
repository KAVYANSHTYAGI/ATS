# Anchored Transport Likelihood (`atl`)

Self-supervised event-camera optical flow with the anchored transport score (ATS), next to the MotionPriorCMax
(MPCM, ECCV 2024) baseline in the same pipeline: same U-Net, data, sequences, batch, AdamW and epoch count.

**The two full-run configs differ in more than the loss**, and any comparison has to say so. MPCM uses the official
settings; ours were tuned on a proxy:

| | ATS (ours) | MPCM |
|---|---|---|
| learning rate | 5e-5 | 1e-4 |
| gradient clipping | 10 | none |
| kernel-width schedule | 4 to 1 px over 30% of steps | none |
| gradient through trajectory-origin solve | stopped (`detach_origin`) | n/a |
| anchors | all events at least 6 px inside the border | n/a |
| weight initialisation | kaiming fan_in | kaiming fan_out (official) |
| smoothness (weight 0.003) | on tile coefficients | on the MPCM lookup-table field |

## Setup
```bash
conda env create -f environment.yml && conda activate atl
pip install -e . --no-deps
source scripts/env.sh                      # compiler settings for the CUDA kernels (built on first use)
python -m pytest -q                        # on a GPU machine this also checks the kernels against brute force
```

## Data (DSEC)
```bash
bash   scripts/data/download_dsec.sh  DATA all
python scripts/data/check_dataset.py  DATA/train --config configs/dsec_ats_v2_full.yaml   # expect 14317 / 1212 windows
```
There is no offline preprocessing: rectification happens at load time and voxelisation on the GPU.

## Train
```bash
bash        scripts/run.sh ats  DATA/train runs/ats_full      # ours, 1 GPU
NGPU=2 bash scripts/run.sh ats  DATA/train runs/ats_full      # 2 GPUs, same effective batch (28)
bash        scripts/run.sh mpcm DATA/train runs/mpcm_full     # baseline
```
The same command resumes from `last.pt`. Any setting can be overridden with `--set key=value`.

## Our method, several seeds, adaptation
```bash
bash scripts/run.sh ours DATA/train runs/ours                        # marked anchored score (configs/dsec_ours_full.yaml)
bash scripts/seeds.sh ours DATA/train runs/seeds "0 1 2"             # train + evaluate (val and night) -> results.csv
bash scripts/adapt.sh START.pt DATA/train runs/adapt "seqA seqB"     # label-free adaptation of a trained U-Net
python scripts/collect_results.py runs/seeds/results.csv             # mean and spread as a table
```
Measured results and what they do and do not support: [docs/RESULTS.md](docs/RESULTS.md). Only DSEC and a synthetic
simulator have loaders; other datasets need one (see below).

## Evaluate and submit
```bash
python scripts/evaluate.py --ckpt runs/ats_full/best.pt --data DATA/train
python scripts/tools/dsec_submit.py --ckpt runs/ats_full/best.pt --test_root DATA/test \
    --timestamps scripts/data/test_timestamps --out submissions/ats
```
`evaluate.py` also reads the official MPCM weights (`unet_dsec_ours-poly-k1_Tab4L7.pth`), which score EPE 1.73 on
the 1212 local validation windows. Local numbers are for screening only: a claim
needs one test-server submission with a frozen config.

## Speed (one RTX 5090, batch 14 x accum 2, all events, all anchors)
| | per optimizer step |
|---|---|
| first implementation | 31 s |
| current, sustained | 2.4 s (full 100-epoch run: about 1.5 days) |

`python tools/profile_step.py --config RUN/config.json --ckpt RUN/last.pt --h 2.86` prints the per-stage breakdown.
Largest remaining parts at h=2.86: U-Net forward+backward 0.75 s, neighbour plan 0.54 s, pair kernels 0.47 s,
visibility correction 0.29 s. The kernels are in `csrc/atl_cuda_pairs.cu`; `ATL_PAIR_KERNEL=1` selects the first
version for comparison.

## Adding a dataset
Register a factory returning `(train, val, (H, W))` (see `atl/data/registry.py`), or point a config at your own:
`dataset: "my_module:factory"`. Only DSEC and a synthetic simulator are implemented.

## Known limits
- Two-process training is tested on CPU (gloo). It has not been run on several real GPUs, so speed-up is unmeasured.
- With several GPUs each rank takes its own event-weighted loss and ranks are averaged, so it is not bit-identical
  to one GPU; with 4 GPUs BatchNorm also sees 7 samples instead of 14.
- The MPCM loss is our re-implementation. Value and gradient match the official `FocusLoss` (`tests/test_mpcm_official.py`).
  Versions before 22 Dec 2026 blurred with 7 taps instead of the official 3; do not reuse MPCM numbers from them.
- Training windows differ slightly from the official loader, for both methods: we keep the first and last window of
  each sequence and end a window at the image timestamp rather than at start + 100 ms.
- A 4-GPU or larger-card speed figure does not exist yet. Time the real run, not a short one: the cost depends on the
  kernel width, which is annealed over the first 30% of training.

More background: `docs/OVERVIEW.md` (project notes, older status), `docs/THEORY.md`, `docs/KERNELS.md`.
