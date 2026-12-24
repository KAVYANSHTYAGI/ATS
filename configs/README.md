# Configs

| File | Purpose |
|---|---|
| `dsec_ours_full.yaml` | full run, our method (marked score) |
| `dsec_ats_v2_full.yaml` | full run, earlier unmarked version; also the base for proxy runs |
| `dsec_mpcm_full.yaml` | full run, MotionPriorCMax baseline with official settings |
| `dsec_ats.yaml`, `dsec_mpcm.yaml` | short early comparison configs where only the loss differs |
| `smoke_synth.yaml` | 3-step CPU check on synthetic data |

Override any key: `--set key=value`, for example `--set loss.marked=false`.
