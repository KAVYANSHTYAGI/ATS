#!/usr/bin/env bash
# Create the conda environment that fits this GPU and install the code.
# Usage: bash run/00_setup_env.sh
source "$(dirname "$0")/common.sh"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${GPU_IDS[0]}")
GLIBC=$(getconf GNU_LIBC_VERSION | awk '{print $2}')
echo "compute capability $CAP, glibc $GLIBC"
awk -v g="$GLIBC" 'BEGIN{split(g,v,"."); exit !(v[1]>2 || (v[1]==2 && v[2]>=28))}' ||
  { echo "glibc $GLIBC is too old for this PyTorch (needs 2.28: Ubuntu 20.04 / DGX OS 5 or newer)"; exit 1; }
ENV_FILE=environment.yml                                                    # CUDA 12.8 build
awk -v c="$CAP" 'BEGIN{exit !(c < 7.5)}' && ENV_FILE=environment-v100.yml  # V100 (7.0): CUDA 12.6 build
echo "environment file: $ENV_FILE"
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$ATL_ENV"; then echo "environment '$ATL_ENV' exists, not recreating"
else conda env create -n "$ATL_ENV" -f "$ENV_FILE"; fi
activate
pip install -e . --no-deps
python - <<'PY'
import torch
x = torch.ones(8, device="cuda").sum().item()       # fails here if this PyTorch build cannot run on the GPU
print("torch", torch.__version__, "runs on", torch.cuda.get_device_name(), "| supports", torch.cuda.get_arch_list())
PY
