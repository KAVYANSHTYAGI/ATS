# source scripts/env.sh   (inside the activated conda env; needed once per shell to compile the CUDA kernels)
: "${CONDA_PREFIX:?activate the conda env first}"
export CUDA_HOME=${CUDA_HOME:-$CONDA_PREFIX}
if [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]; then
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="$CXX"
fi
# The kernels are compiled for the GPU that is visible. To force one, e.g. export TORCH_CUDA_ARCH_LIST=12.0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export PYTHONUNBUFFERED=1
