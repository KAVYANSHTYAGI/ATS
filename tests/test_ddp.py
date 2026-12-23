"""Multi-process training path (runs on CPU, so it needs no GPU)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_two_process_training(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ATL_NO_CUDA="1", OMP_NUM_THREADS="2",
               PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                        str(ROOT / "tests" / "ddp_worker.py"), str(tmp_path)], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0 and "DDP_OK 2" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
