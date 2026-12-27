# atl: self-supervised event-camera optical flow (ICML 2027: abstract 14 Jan, paper 22 Jan)

Background and status: `README.md`. File-by-file: `docs/CODE_MAP.md`. Read `docs/PROTOCOL.md` (end of file first) before
proposing or judging an experiment.

## Commands
```bash
conda activate atl && source scripts/env.sh       # env.sh once per shell, or the CUDA kernels do not build
python -m pytest -q                               # about 2 min on a GPU; a GPU machine must show no skips
bash scripts/run.sh {ours|ats|mpcm} DATA/train OUT [--set key=value]
```
Full runbook: `docs/RUNNING.md`.
Ordered experiment scripts: `run/README.md` (settings in `run/config.sh`). V100 needs `environment-v100.yml`.

## Invariants (tests guard them; keep them true)
* Events are packed flat arrays with a batch index `b`, sorted by (b, t). Order is (x, y). `t` is in [0, 1] per window.
* Flow is in pixels per window. MPCM's official coefficient order is [y, x]; `PixelTrajectories` converts.
* The network input uses all events; `max_events` limits only the loss.
* Every CUDA kernel has a brute-force torch reference in `atl/ops/reference.py`; change both and test value and gradient.
* `loss_chunk` must equal the whole-batch loss (`tests/test_chunked_loss.py`).
* The MPCM loss matches the official `FocusLoss` (`tests/test_mpcm_official.py`). A change there makes it no longer MPCM.

## Gotchas
* Guo's network (`atl/models/e2fai.py`) takes **un-normalised** voxels (`normalize=None`); ours takes mean/std voxels.
* Flow TV weight 10 (Guo's) collapses our re-implementation to zero flow. Use `flow_pool=16` with `flow_tv=1.0`, and call it
  "Guo-style": their training code is not public and ours lacks temporal consistency.
* Proxy runs must pass `resume=false`, a fresh `out_dir`, and their own `ATL_BUILD_DIR` if another run is compiling.
* Resume restores model, optimiser and step, not the data order.
* Older MPCM numbers (before 22 Dec 2026) used a wrong blur. Do not reuse them.
* `docs/archive/` and `research/` are history and contain claims since refuted.

## Research rules
* Write the test, its metric and its pass threshold into `docs/PROTOCOL.md` **before** running it. Thresholds stay as written.
* Night-recording labels are for reporting only, never for choosing settings. Adaptation reports the last step.
* Report `last.pt`, not the best checkpoint on validation. A paper number needs a frozen config and one test submission.
* Every number in a document comes from a log. A failed or missing result is written as such.
* Guo's code and weights carry no licence: evaluate them, do not copy them into the repository.

## Working practice
* One training run per GPU. Note the process id and stop only your own runs.
* Keep at least 45 GB of disk free; ask before deleting data.
* Commit and push only when asked, under the owner's git identity, with no co-author or tool attribution lines.
* Explain results in plain words.
