# Scripts

| Path | Purpose |
|---|---|
| `run.sh` | train one method (`ours`, `ats`, `mpcm`), 1, 2 or 4 GPUs, resumable |
| `seeds.sh` | train several seeds, evaluate day and night, print a table |
| `adapt.sh` | continue training a given network on new recordings without labels |
| `train.py` | training entry point behind the shell scripts |
| `evaluate.py` | error of a checkpoint (ours, official MPCM, or Guo et al.) |
| `collect_results.py` | table from the result csv files |
| `env.sh` | compiler settings for the CUDA kernels; source once per shell |
| `data/` | download and check DSEC |
| `tools/` | convert MPCM weights, write a test-set submission |
| `experiments/` | one script per research test |
