"""Read-only observation of the resident service and planner file chronology.

It never attaches to, pauses, restarts or sends work to a process. The result
records a possible stale in-memory load and deliberately does not certify it.
"""
from __future__ import annotations
import datetime,json,os,subprocess
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
rd = Real273.rd
save = Real273.save
sha = Real273.sha

OUT=ROOT/'docs/research/288-shared-deadlines'
SOURCE=ROOT.parent/'sglang-0.5.16/python/sglang/srt/memory/scheduler/service_plan.py'
PYC=SOURCE.parent/'__pycache__'/'service_plan.cpython-312.pyc'
OVERLAY_PYC=ROOT/'overlay/python/sglang/srt/memory/scheduler/__pycache__'/'service_plan.cpython-312.pyc'


class PlannerIdentity289:
    Real273 = Real273
    OUT = OUT
    OVERLAY_PYC = OVERLAY_PYC
    PYC = PYC
    Path = Path
    ROOT = ROOT
    SOURCE = SOURCE
    datetime = datetime
    json = json
    os = os
    rd = rd
    save = save
    sha = sha
    subprocess = subprocess

    @staticmethod
    def _stat(p):
        st=p.stat()
        return dict(path=str(p),mtime=PlannerIdentity289.datetime.datetime.fromtimestamp(st.st_mtime,PlannerIdentity289.datetime.timezone.utc).isoformat(),
                    size=st.st_size,sha256=PlannerIdentity289.sha(p))



    @staticmethod
    def run():
        ps=PlannerIdentity289.subprocess.run(['ps','-eo','pid=,ppid=,lstart=,cmd='],capture_output=True,text=True,check=True)
        rows=[]
        for line in ps.stdout.splitlines():
            if 'sglang::scheduler' in line:
                rows.append(line.strip())
        service=None
        if rows:
            fields=rows[0].split(None,7)
            service=dict(pid=int(fields[0]),ppid=int(fields[1]),started=' '.join(fields[2:7]),cmd=fields[7])
        historical=PlannerIdentity289.rd(PlannerIdentity289.ROOT/'memledger_lab/results/joint277/e/trial/loaded.json')['modules']['sglang.srt.memory.scheduler.service_plan']
        sm=PlannerIdentity289.SOURCE.stat().st_mtime
        started_epoch=None
        if service:
            q=PlannerIdentity289.subprocess.run(['ps','-p',str(service['pid']),'-o','etimes='],capture_output=True,text=True,check=True)
            elapsed=int(q.stdout.strip())
            started_epoch=PlannerIdentity289.datetime.datetime.now(PlannerIdentity289.datetime.timezone.utc).timestamp()-elapsed
        result=dict(schema='planner_process_observation.v1',
            generated_at=PlannerIdentity289.datetime.datetime.now(PlannerIdentity289.datetime.timezone.utc).isoformat(),
            process=service,source=PlannerIdentity289._stat(PlannerIdentity289.SOURCE),historical_hash=historical,
            source_pyc=PlannerIdentity289._stat(PlannerIdentity289.PYC) if PlannerIdentity289.PYC.exists() else None,
            overlay_pyc=PlannerIdentity289._stat(PlannerIdentity289.OVERLAY_PYC) if PlannerIdentity289.OVERLAY_PYC.exists() else None,
            process_started_before_source_rewrite=(started_epoch is not None and started_epoch<sm),
            current_source_matches_historical=(PlannerIdentity289.sha(PlannerIdentity289.SOURCE)==historical),
            status='stale_process_possible_not_proven',
            safe_read_only=True,
            action_taken='none')
        PlannerIdentity289.OUT.mkdir(parents=True,exist_ok=True);PlannerIdentity289.save(PlannerIdentity289.OUT/'planner_process_observation.json',result)
        print(PlannerIdentity289.json.dumps(result,ensure_ascii=False,indent=2))
        return 0


if __name__=='__main__':
    raise SystemExit(PlannerIdentity289.run())
