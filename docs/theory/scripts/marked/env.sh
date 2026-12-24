export CUDA_VISIBLE_DEVICES="" ATL_NO_CUDA=1 ATL_BUILD_DIR=/tmp/claude-1002/s/255081638430/scratchpad/theory4/build OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTHONPATH=/home/tyagi/atl_dev PYTHONDONTWRITEBYTECODE=1
mkdir -p $ATL_BUILD_DIR
py(){ (ulimit -v 40000000; nice -n 19 /home/tyagi/miniconda3/envs/atl/bin/python "$@"); }
