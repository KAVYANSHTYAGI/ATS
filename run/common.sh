# Shared by the numbered scripts: repository root, settings, conda environment, log file, seeds over GPUs.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/run/config.sh"
STEP=$(basename "$0" .sh)
mkdir -p "$ROOT/run/logs"
LOG="$ROOT/run/logs/${STEP}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; [ $rc -eq 0 ] && s=OK || s="FAILED (exit $rc)"; echo "== $STEP $s  $(date "+%F %T")  log: $LOG"' EXIT
trap 'trap - INT TERM; kill 0' INT TERM             # Ctrl-C also stops the runs started on the other GPUs
echo "== $STEP started $(date '+%F %T')  commit $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo ?)"
echo "   DATA=$DATA"
echo "   OUT=$OUT  GPUS=$GPUS  SEEDS=$SEEDS  BATCH=$BATCH x ACCUM=$ACCUM"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
read -ra GPU_IDS <<< "$GPUS"
export CUDA_VISIBLE_DEVICES=${GPU_IDS[0]}           # single-GPU steps use the first one
TRAIN_SET=(--set batch_size=$BATCH --set accum_steps=$ACCUM --set num_workers=$WORKERS)

# activate the environment (00_setup_env.sh creates it first)
activate() {
  set +eu                                           # conda's own scripts are not strict-mode safe
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ATL_ENV" || { echo "no conda environment '$ATL_ENV': run step 00"; exit 1; }
  set -e
  unset VIRTUAL_ENV PYTHONHOME                      # an active virtualenv would otherwise shadow conda's python
  export PATH="$CONDA_PREFIX/bin:$PATH"; hash -r
  source "$ROOT/scripts/env.sh"
}
need_dir() { [ -d "$1" ] || { echo "missing folder: $1   (check DATA in run/config.sh, or run step 01)"; exit 1; }; }

# per_seed FUNCTION : call "FUNCTION seed" for every seed, spread over the GPUs, one log file per seed
per_seed() {
  local i=0 fail=0 s g p pids=()
  for s in $SEEDS; do
    g=${GPU_IDS[$((i % ${#GPU_IDS[@]}))]}; i=$((i + 1))
    echo "seed $s on GPU $g, log: ${LOG%.log}_seed$s.log"
    ( export CUDA_VISIBLE_DEVICES=$g; "$1" "$s" ) > "${LOG%.log}_seed$s.log" 2>&1 &
    pids+=($!)
    if [ ${#pids[@]} -eq ${#GPU_IDS[@]} ]; then for p in "${pids[@]}"; do wait "$p" || fail=1; done; pids=(); fi
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail -eq 0 ] || { echo "a seed failed: read the _seed*.log files"; exit 1; }
}
cd "$ROOT"
