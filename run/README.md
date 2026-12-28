# What to run, in order

All commands are run from the repository root. **First set your paths in [config.sh](config.sh)** (`DATA`, `OUT`,
`SEEDS`, `NGPU`). Every script activates the conda environment itself, stops at the first error and writes its full
output to `run/logs/<step>_<date>.log`.

```
$DATA/                      set in run/config.sh (default: data/dsec)
  train/<recording>/        training, validation and night recordings (filled by step 01)
  test/<recording>/         the 7 public-test recordings
```

## Dataset: DSEC (https://dsec.ifi.uzh.ch), about 80 GB
| part | recordings | used for |
|---|---|---|
| train | the 24 in `scripts/data/official_train_seqs.txt` | training (no flow labels used) |
| validation | zurich_city_05_b, 11_c | "day" score |
| night evaluation | zurich_city_09_a, 10_a, 10_b (01_a is downloaded too) | "night" score, 300 windows |
| night adaptation | zurich_city_09_b, 09_c, 09_d, 09_e | step 08, no labels |
| test | 7 recordings, window times in `scripts/data/test_timestamps/` | step 09 |

**Preprocessing: there is no separate step.** Events are rectified while loading and voxel grids are built on the GPU.
Step 02 only checks that everything is present and readable.

## Machine: 3 x V100 DGXS 32 GB
* Step 00 sees a V100 and uses `environment-v100.yml` (CUDA 12.6). The main `environment.yml` (CUDA 12.8) cannot
  run on a V100 at all. It needs Ubuntu 20.04 / DGX OS 5 or newer (glibc 2.28).
* Steps 06-09 run **one seed on each GPU**, so three seeds take as long as one. Check the GPU numbers with
  `nvidia-smi` and set `GPUS` in `config.sh` (a DGX Station may have a fourth card).
* MPCM needs **KeOps** for its neighbour search. If KeOps cannot be imported, the code falls back to brute force without
  a warning, and a full batch then asks for more than 60 GB. `scripts/env.sh` sets the paths KeOps needs;
  `tests/test_knn.py` (step 03) fails if it does not work.
* If a run stops with "out of memory", set `BATCH=7 ACCUM=4` and use it for **every** method, and report it: batch
  normalisation then sees 7 windows instead of 14. Our runs used up to 31 GB on a 32 GB card.
* Long steps should run inside `tmux` or `nohup`, so closing the terminal does not stop them.

## Order
| step | command | what it does |
|---|---|---|
| 00 | `bash run/00_setup_env.sh` | environment and code (downloads several GB) |
| 01 | `bash run/01_download_data.sh` | download the data |
| 02 | `bash run/02_check_data.sh` | check the data; expect 14317 train and 1212 validation windows |
| 03 | `bash run/03_tests.sh` | tests; expect none failed or skipped |
| 04 | `bash run/04_smoke.sh` | 10 training steps per method, to catch setup problems |
| 05 | `bash run/05_time_it.sh` | **measure speed and memory; decide the plan from this** |
| 06 | `bash run/06_train_ours.sh` | **experiment 1: our method**, seeds 0-2, day and night scores |
| 07 | `bash run/07_train_mpcm.sh` | **experiment 2: baseline** (MotionPriorCMax), same data and seeds |
| 08 | `bash run/08_train_mpcm_smoothed.sh` | **experiment 3: control**, baseline with output smoothing |
| 09 | `START=net.pt bash run/09_adapt.sh` | **experiment 4: adaptation** to night without labels |
| 10 | `CKPT=net.pt bash run/10_submit.sh` | **experiment 5: test set**, only after settings are frozen |

Steps 00-05 must pass before 06. An interrupted training step resumes from its last checkpoint (saved every
2 epochs) when you run it again.

### Speed and memory
Measured with step 05 on **one RTX 5090** at the real batch size (26 December 2026), training only:

| method | seconds per step | per seed (100 epochs) | peak GPU memory |
|---|---|---|---|
| ours | 2.2 at the start, 1.9 later | 27-31 h | 29.7 GB |
| baseline (MPCM) | 2.45 | about 35 h | 26.8 GB |

Measured on a **DGX Station with V100 32 GB cards** (26-27 December 2026), from the first 29 hours of full seed 0 runs, one run
per card, 6 data-loading processes each. Validation is included. Memory is what `nvidia-smi` shows for the card, so not
directly comparable with the table above.

| method | seconds per step | per seed (estimate) | GPU memory |
|---|---|---|---|
| ours | 8.5 at the start, 6.6 at step 13,800 | about 4 days | 30.8 GB, once 31.6 GB in a short timing run |
| MPCM + smoothing (step 08) | 6.8 | about 4 days | 30.4 GB |
| baseline (MPCM) | 12-14, on a card that was slowing down from heat | about 7 days there | 30.3 GB |

The baseline has not been timed on a cool card. 29.7 GB leaves little room on 32 GB. Run step 05 first: it prints
speed and memory for your machine, and check `nvidia-smi` for low clocks at high temperature. If the runs are too long,
any shortening (fewer epochs) must be the same for every method.

## Why each experiment
* **1 vs 2** is the main comparison. The two differ in more than the loss (learning-rate schedule, gradient clipping,
  weight initialisation), so say so when reporting it.
* **3** matters: in short runs, output smoothing alone removed most of the baseline's night failure. If it also does
  at full length, our night claim has to be narrowed. See [../docs/RESULTS.md](../docs/RESULTS.md).
* **4** repeats our night repair. `START` is our checkpoint from experiment 1, or MPCM's official weights (from their
  authors) converted with `python scripts/tools/convert_mpcm_checkpoint.py weights.ckpt mpcm_official.pt`.
* **5** gives the only officially comparable number. Upload `$OUT/submission` to the DSEC website once per method.

## Where results go
* `$OUT/<experiment>/results.csv`: one row per seed and split; a table is printed at the end of each step.
* `$OUT/<experiment>/<run>/log.jsonl`: training curve. `last.pt` is the checkpoint we report.
* `run/logs/`: screen output of every step (not stored in git). Please send these back if something fails.

## Reference logs
[reference_logs/](reference_logs/) holds the output of every step from our machine (**one RTX 5090**, 26 December 2026, `environment.yml`), so
you can compare. **Steps 06-09 were cut to a few steps there: their scores are meaningless** and only show that the
pipeline runs. Step 05's log is a real measurement. `full_training_first_epochs.log` is the start of a real full run of our method, which was stopped at
about step 6600 of 51100.

## Not yet checked
On V100s, the test suite (80 tests, none skipped) and the first 29 hours of the three seed 0 runs work, in an
environment with the same PyTorch and CUDA versions but built by hand; the numbered scripts themselves have not been
run there. Also unchecked: seeds on different GPUs (tried only as two seeds sharing one GPU), a full
100-epoch run to the end, a submission accepted by the server, and downloading the night recordings from scratch (the
DSEC server did not answer from our machine). Send back the logs of steps 00-05 before starting the long runs.
