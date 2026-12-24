export CUDA_VISIBLE_DEVICES="" ATL_NO_CUDA=1 ATL_BUILD_DIR=/tmp/claude-1002/s/255081638430/scratchpad/theory2/build OMP_NUM_THREADS=6 PYTHONPATH=/home/tyagi/atl_release PYTHONDONTWRITEBYTECODE=1
py(){ (ulimit -v 40000000; nice -n 19 /home/tyagi/miniconda3/envs/atl/bin/python "$@"); }
