# Running it

**To run the experiments in order, use [run/README.md](../run/README.md)** (numbered scripts, V100 support). This page
explains the underlying commands; its timings are from an RTX 5090.

## 1. Install
```bash
git clone https://github.com/KAVYANSHTYAGI/ATS.git && cd ATS
conda env create -f environment.yml          # downloads several GB
conda activate atl && pip install -e . --no-deps
source scripts/env.sh                        # once per shell
python -m pytest -q                          # expect all passed, none skipped, on a GPU machine
```
Linux with an NVIDIA GPU and a recent driver (CUDA 12.8 or newer). The CUDA kernels compile on first use, into
`~/.cache/atl_ext` (override with `ATL_BUILD_DIR`).

## 2. Data
```bash
bash scripts/data/download_dsec.sh DATA train     # 24 training + 2 day-validation recordings
bash scripts/data/download_dsec.sh DATA night     # night evaluation and adaptation recordings
bash scripts/data/download_dsec.sh DATA test      # 7 public-test recordings (only for a submission)
python scripts/data/check_dataset.py DATA/train --config configs/dsec_ours_full.yaml   # expect 14317 and 1212 windows
```
About 80 GB once unpacked, more while downloading. The script can be re-run; finished recordings are skipped.
No preprocessing step: rectification happens at load time, voxel grids are built on the GPU.

## 3. Train
```bash
bash scripts/run.sh ours DATA/train runs/ours_s0                       # our method, seed 0
NGPU=2 bash scripts/run.sh ours DATA/train runs/ours_s0                # 2 GPUs
bash scripts/run.sh ours DATA/train runs/ours_s1 --set seed=1
bash scripts/seeds.sh ours DATA/train runs/seeds "0 1 2"               # train + day + night evaluation + table
bash scripts/seeds.sh mpcm DATA/train runs/seeds_mpcm "0 1 2"          # baseline
# control that threatens our night claim: sharpness loss with 16 px output smoothing
bash scripts/run.sh mpcm DATA/train runs/mpcm_pool_s0 --set flow_pool=16 --set flow_tv=1.0
```
Running the same command again resumes from `OUT/last.pt` (saved every 2 epochs).

| Method (`run.sh`) | Config | One run on one RTX 5090 |
|---|---|---|
| `ours` | `configs/dsec_ours_full.yaml`, marked score, cosine learning rate | about 27-31 h (1.9-2.2 s per step, 51,100 steps) |
| `ats` | `configs/dsec_ats_v2_full.yaml`, earlier unmarked version | similar |
| `mpcm` | `configs/dsec_mpcm_full.yaml`, baseline with official settings | about 35 h (2.45 s per step; an earlier 9 h figure was wrong) |

GPU memory: our runs used up to 31 GB of a 32 GB card. A smaller card is untested; lower `batch_size` and raise
`accum_steps` to keep their product at 28.

Differences between `ours` and `mpcm` besides the loss (state them in any comparison): learning-rate schedule (cosine vs
constant), gradient clipping (10 vs none), weight initialisation (fan_in vs fan_out), blob-width schedule.

## 4. Evaluate
```bash
python scripts/evaluate.py --ckpt runs/ours_s0/last.pt --data DATA/train                      # day
python scripts/evaluate.py --ckpt runs/ours_s0/last.pt --data DATA/train --max-windows 300 \
    --seqs zurich_city_09_a zurich_city_10_a zurich_city_10_b                                 # night
python scripts/collect_results.py runs/*/results.csv
```
`evaluate.py` also reads the official MPCM weights (`.pth`) and Guo et al.'s public checkpoint. Download those from
their authors; they are not in this repository.

## 5. Adapt a trained network without labels
```bash
bash scripts/adapt.sh START.pt DATA/train runs/adapt "zurich_city_09_b zurich_city_09_c zurich_city_09_d zurich_city_09_e"
```
`START.pt` is our checkpoint, or MPCM's converted with `scripts/tools/convert_mpcm_checkpoint.py`.

## 6. Submit to the public test set
```bash
python scripts/tools/dsec_submit.py --ckpt runs/ours_s0/last.pt --test_root DATA/test \
    --timestamps scripts/data/test_timestamps --out submissions/ours
```
Zip the sequence folders and upload on the DSEC website. Freeze the settings first; submit once per method.

## Checked and not checked (24 December 2026)
Checked on one RTX 5090, from a clean clone, with short runs: the three training methods, resume, `seeds.sh`,
`adapt.sh`, `evaluate.py`, test-set inference, and the full test suite.

Not checked: more than one GPU (the multi-process path is tested on CPU only); cards with less than 32 GB; a full
100-epoch run to the end; a submission accepted by the server.
