"""Reproduce chapter 248 from project root. No GPU, service or deployment entry points."""
import argparse
import hashlib
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["tests","replay","audit","all"], default="all", nargs="?")
    ap.add_argument("--export",action="store_true",help="include gzip/base64 of the paired table")
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must stay enabled")
    root=Path(__file__).resolve().parents[3]
    os.chdir(root)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                      PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(root.parent/"sglang-0.5.16"/"python"))
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if args.mode == "all":
        # Unit tests import fixtures and may mutate process-wide library state.
        # Keep replay and audit independent, just as in the archived experiment.
        import subprocess
        for mode in ("tests", "replay", "audit"):
            cmd=[sys.executable, "-B", "-u", str(Path(__file__).resolve()), mode]
            if mode == "audit" and args.export:
                cmd.append("--export")
            subprocess.run(cmd, check=True)
        print("G3CHECK COMPLETE all", flush=True)
        return
    import sglang.srt, torch
    overlay=root/"overlay"/"python"/"sglang"/"srt"
    sglang.srt.__path__ = [str(overlay),*sglang.srt.__path__]
    from sglang.srt.memory.scheduler import staged, release_bound, unified
    from sglang.srt.memory.lifecycle import recovery
    from sglang.srt.memory.resource import batch_capacity
    for module in (staged,release_bound,unified,recovery,batch_capacity):
        assert Path(module.__file__).resolve().is_relative_to(overlay)
    assert not torch.cuda.is_initialized()
    print("G3CHECK",sys.version.split()[0],torch.__version__,root,flush=True)
    tests="memledger_lab/bench/tests/"
    base="overlay/python/sglang/srt/memory/"
    paths=([base+x+".py" for x in (
        "scheduler/unified","scheduler/staged","scheduler/release_bound",
        "lifecycle/recovery","lifecycle/retirement","lifecycle/prefix",
        "resource/batch_capacity","scheduler/service_plan","ledger/service_path",
        "scheduler/vdq","params","slo")]+[tests+x+".py" for x in (
        "test_unified_g2","test_recovery_g2","test_identity_g2","test_staged_g3",
        "test_bound_g3","replay_shadow_g2","audit_bound_g3","check_g3_cpu",
        "retained236","closed230","replay_service223")])
    for f in paths:
        print(hashlib.sha256(Path(f).read_bytes()).hexdigest(),"",f,flush=True)
    if args.mode in ("tests","all"):
        import pytest
        t=("unified_g2","recovery_g2","identity_g2","staged_g3","bound_g3",
           "retirement_c34","prefix_c2","l2_actions","native_g1","capacity_r4",
           "receipts_r3","ownership_r2","service229","service249")
        unit="overlay/test/registered/unit/memory/test_resource_"
        rc=pytest.main(["-q","-s","-p","no:cacheprovider","--noconftest","--tb=short"]+
                       [tests+"test_"+x+".py" for x in t]+
                       [unit+x+".py" for x in ("availability","adapters","pools")])
        if rc:
            raise SystemExit(rc)
    if args.mode in ("replay","all"):
        import replay_shadow_g2
        replay_shadow_g2.main()
    if args.mode in ("audit","all"):
        import audit_bound_g3
        audit_bound_g3.main(export=args.export)
    assert not torch.cuda.is_initialized()
    print("G3CHECK COMPLETE",args.mode,"cuda_initialized=False",flush=True)


if __name__=="__main__":
    main()
