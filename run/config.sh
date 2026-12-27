# ============================================================================
#  EDIT THESE FIRST. Every numbered script reads this file.
#  (Or set them in the shell:  DATA=/big/disk/dsec bash run/02_check_data.sh)
# ============================================================================
DATA=${DATA:-$ROOT/data/dsec}      # DSEC folder; holds train/ and test/   (about 80 GB)
OUT=${OUT:-$ROOT/runs/paper}       # checkpoints and result tables
GPUS=${GPUS:-"0 1 2"}              # GPU numbers as nvidia-smi lists them; one seed runs on each
SEEDS=${SEEDS:-"0 1 2"}            # seeds for steps 06-09
BATCH=${BATCH:-14}                 # out of memory on 32 GB?  use BATCH=7 ACCUM=4, for EVERY method
ACCUM=${ACCUM:-2}                  # keep BATCH x ACCUM = 28
WORKERS=${WORKERS:-8}              # data-loading processes per training run
ATL_ENV=${ATL_ENV:-atl}            # conda environment name
