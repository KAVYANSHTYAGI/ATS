# source scripts/env.sh   (inside the activated conda env; needed once per shell to compile the CUDA kernels)
: "${CONDA_PREFIX:?activate the conda env first}"
export CUDA_HOME=${CUDA_HOME:-$CONDA_PREFIX}
if [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]; then
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="$CXX"
fi
# KeOps (neighbour search of the MPCM loss) wants cuda.h and nvrtc.h in one folder and an unversioned libnvrtc.so. The CUDA 12.6
# environment (V100) has them in different packages, and KeOps then fails to import: collect links to them in one place.
_nv="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia"
_inc="$CONDA_PREFIX/targets/x86_64-linux/include" _k="$CONDA_PREFIX/keops_cuda"
if [ -z "${CUDA_PATH:-}" ] && [ -e "$_nv/cuda_nvrtc/lib/libnvrtc-builtins.so.12.6" ] && [ -e "$_inc/cuda.h" ]; then
  mkdir -p "$_k/include" "$_k/lib"
  ln -sfn "$_inc"/* "$_k/include/"
  ln -sfn "$_nv/cuda_nvrtc/include/nvrtc.h" "$_k/include/nvrtc.h"
  ln -sfn "$_nv/cuda_nvrtc/lib/libnvrtc-builtins.so.12.6" "$_k/lib/"
  for _l in "$_nv/cuda_nvrtc/lib/libnvrtc.so.12" "$_nv/cuda_runtime/lib/libcudart.so.12"; do
    _n=$(basename "$_l"); ln -sfn "$_l" "$_k/lib/$_n"; ln -sfn "$_l" "$_k/lib/${_n%.12}"
  done
  export CUDA_PATH="$_k"
  export LD_LIBRARY_PATH="$_k/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" LIBRARY_PATH="$_k/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
unset _nv _inc _k _l _n
# The kernels are compiled for the GPU that is visible. To force one, e.g. export TORCH_CUDA_ARCH_LIST=12.0
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export PYTHONUNBUFFERED=1
