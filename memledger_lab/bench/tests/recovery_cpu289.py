"""Run the CPU-only recovery contract suite.

The suite checks atomic eviction, idempotent migration, no ghost admission,
version fencing and queue cleanup. It does not claim real GPU recovery.
"""
from __future__ import annotations
import datetime,json,os,subprocess,sys
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
save = Real273.save

OUT=ROOT/'docs/research/288-shared-deadlines'


class RecoveryCpu289:
    Real273 = Real273
    OUT = OUT
    Path = Path
    ROOT = ROOT
    datetime = datetime
    json = json
    os = os
    save = save
    subprocess = subprocess
    sys = sys

    @staticmethod
    def run():
        env=RecoveryCpu289.os.environ.copy()
        env['CUDA_VISIBLE_DEVICES']=''
        env['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
        tests=['memledger_lab/bench/tests/test_service223.py',
               'memledger_lab/bench/tests/test_service225.py',
               'memledger_lab/bench/tests/test_service226.py']
        cmd=[RecoveryCpu289.sys.executable,'-m','pytest','-q',*tests,'--disable-warnings','--maxfail=1']
        p=RecoveryCpu289.subprocess.run(cmd,cwd=RecoveryCpu289.ROOT,text=True,capture_output=True,env=env)
        tail=p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
        result=dict(schema='recovery_cpu.v1',
                    generated_at=RecoveryCpu289.datetime.datetime.now(RecoveryCpu289.datetime.timezone.utc).isoformat(),
                    command=cmd,returncode=p.returncode,summary_line=tail,
                    passed=(p.returncode==0 and 'passed' in tail),
                    gpu_started=False,scope='CPU contract tests only',
                    real_failure_trace=False,online_enabled=False,
                    stdout_tail='\\n'.join(p.stdout.strip().splitlines()[-3:]),
                    stderr_tail='\\n'.join(p.stderr.strip().splitlines()[-3:]))
        RecoveryCpu289.OUT.mkdir(parents=True,exist_ok=True);RecoveryCpu289.save(RecoveryCpu289.OUT/'recovery_cpu.json',result)
        print(RecoveryCpu289.json.dumps(result,ensure_ascii=False,indent=2))
        return p.returncode


if __name__=='__main__':
    raise SystemExit(RecoveryCpu289.run())
