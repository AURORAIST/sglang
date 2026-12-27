"""Load real SGLang in isolation from the lightweight unit-test package stubs."""
import os,sys,subprocess
from pathlib import Path

def test_native_reclaim_cpu():
    path=Path(__file__).with_name("probe_native232.py")
    subprocess.run([sys.executable,"-m","pytest","-q","--tb=short",str(path),
                    str(path.with_name("probe_publish252.py")),
                    str(path.with_name("probe_reopen253.py"))],
        cwd=path.parent,env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1"),
        check=True,timeout=150)
